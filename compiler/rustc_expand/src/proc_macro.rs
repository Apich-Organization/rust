use rustc_ast as ast;
use rustc_ast::tokenstream::TokenStream;
use rustc_data_structures::AtomicRef;
use rustc_data_structures::profiling::TimingGuard;
use rustc_errors::ErrorGuaranteed;
use rustc_parse::parser::{AllowConstBlockItems, ForceCollect, Parser};
use rustc_proc_macro as pm;
use rustc_session::Session;
use rustc_session::config::ProcMacroExecutionStrategy;
use rustc_span::profiling::SpannedEventArgRecorder;
use rustc_span::{LocalExpnId, Span};

use crate::base::{self, *};
use crate::{diagnostics, proc_macro_server};

fn exec_strategy(sess: &Session) -> impl pm::bridge::server::ExecutionStrategy + 'static {
    pm::bridge::server::MaybeCrossThread {
        cross_thread: sess.opts.unstable_opts.proc_macro_execution_strategy
            == ProcMacroExecutionStrategy::CrossThread,
    }
}

fn record_expand_proc_macro<'a>(
    ecx: &ExtCtxt<'a>,
    name: &'static str,
    span: Span,
) -> TimingGuard<'a> {
    ecx.sess.prof.generic_activity_with_arg_recorder(name, |recorder| {
        recorder.record_arg_with_span(ecx.sess.source_map(), ecx.expansion_descr(), span);
    })
}

fn try_cached_proc_macro<E, F>(
    ecx: &mut ExtCtxt<'_>,
    macro_kind: u64,
    key_material: &str,
    span: Span,
    compute: F,
) -> Result<TokenStream, E>
where
    F: FnOnce(&mut ExtCtxt<'_>) -> Result<TokenStream, E>,
{
    let meta_tag = format!("{:?}:{}", ecx.sess.edition(), ecx.ecfg.crate_name);
    let meta_hash = rustc_jit_hooks::fnv1a_64(meta_tag.as_bytes());
    let token_hash = rustc_jit_hooks::fnv1a_64(key_material.as_bytes());
    if let Some(cached) = rustc_jit_hooks::proc_macro_cache().get(macro_kind, meta_hash, token_hash)
        && let Ok(src) = std::str::from_utf8(&cached)
    {
        let filename = rustc_span::FileName::macro_expansion_source_code(src);
        match rustc_parse::source_str_to_stream(
            &ecx.sess.psess,
            filename,
            src.to_owned(),
            Some(span),
        ) {
            Ok(ts) => return Ok(ts),
            Err(diags) => {
                for d in diags {
                    d.cancel();
                }
            }
        }
    }
    let env_deps_before = ecx.sess.env_depinfo.borrow().len();
    let file_deps_before = ecx.sess.file_depinfo.borrow().len();
    let errs_before = ecx.dcx().err_count();
    let out = compute(ecx)?;
    let env_deps_after = ecx.sess.env_depinfo.borrow().len();
    let file_deps_after = ecx.sess.file_depinfo.borrow().len();
    let errs_after = ecx.dcx().err_count();
    if env_deps_after == env_deps_before
        && file_deps_after == file_deps_before
        && errs_after == errs_before
    {
        let rendered = rustc_ast_pretty::pprust::tts_to_string(&out);
        rustc_jit_hooks::proc_macro_cache().insert(
            macro_kind,
            meta_hash,
            token_hash,
            std::sync::Arc::from(rendered.into_bytes()),
        );
    }
    Ok(out)
}

pub struct BangProcMacro {
    pub client: pm::bridge::client::Client,
}

impl base::BangProcMacro for BangProcMacro {
    fn expand(
        &self,
        ecx: &mut ExtCtxt<'_>,
        span: Span,
        input: TokenStream,
    ) -> Result<TokenStream, ErrorGuaranteed> {
        let _timer = record_expand_proc_macro(ecx, "expand_proc_macro", span);

        let proc_macro_backtrace = ecx.ecfg.proc_macro_backtrace;
        let strategy = exec_strategy(ecx.sess);
        if ecx.sess.opts.unstable_opts.jit_proc_macro_cache
            && std::env::var("CARGO_JIT_UNSAFE_PROCMACRO_CACHE").as_deref() == Ok("1")
        {
            let input_str = rustc_ast_pretty::pprust::tts_to_string(&input);
            let descr = ecx.expansion_descr();
            let key = format!("{}:{descr}:{}:{input_str}", descr.len(), input_str.len());
            return try_cached_proc_macro(ecx, 1, &key, span, |ecx| {
                let server = proc_macro_server::Rustc::new(ecx);
                self.client.run1(&strategy, server, input, proc_macro_backtrace).map_err(|e| {
                    ecx.dcx().emit_err(diagnostics::ProcMacroPanicked {
                        span,
                        message: e
                            .into_string()
                            .map(|message| diagnostics::ProcMacroPanickedHelp { message }),
                    })
                })
            });
        }
        let server = proc_macro_server::Rustc::new(ecx);
        self.client.run1(&strategy, server, input, proc_macro_backtrace).map_err(|e| {
            ecx.dcx().emit_err(diagnostics::ProcMacroPanicked {
                span,
                message: e
                    .into_string()
                    .map(|message| diagnostics::ProcMacroPanickedHelp { message }),
            })
        })
    }
}

pub struct AttrProcMacro {
    pub client: pm::bridge::client::Client,
}

impl base::AttrProcMacro for AttrProcMacro {
    fn expand(
        &self,
        ecx: &mut ExtCtxt<'_>,
        span: Span,
        annotation: TokenStream,
        annotated: TokenStream,
    ) -> Result<TokenStream, ErrorGuaranteed> {
        let _timer = record_expand_proc_macro(ecx, "expand_proc_macro", span);

        let proc_macro_backtrace = ecx.ecfg.proc_macro_backtrace;
        let strategy = exec_strategy(ecx.sess);
        if ecx.sess.opts.unstable_opts.jit_proc_macro_cache
            && std::env::var("CARGO_JIT_UNSAFE_PROCMACRO_CACHE").as_deref() == Ok("1")
        {
            let ann = rustc_ast_pretty::pprust::tts_to_string(&annotation);
            let item = rustc_ast_pretty::pprust::tts_to_string(&annotated);
            let descr = ecx.expansion_descr();
            let key = format!("{}:{descr}:{}:{ann}:{}:{item}", descr.len(), ann.len(), item.len());
            return try_cached_proc_macro(ecx, 2, &key, span, |ecx| {
                let server = proc_macro_server::Rustc::new(ecx);
                self.client
                    .run2(&strategy, server, annotation, annotated, proc_macro_backtrace)
                    .map_err(|e| {
                        ecx.dcx().emit_err(diagnostics::CustomAttributePanicked {
                            span,
                            message: e.into_string().map(|message| {
                                diagnostics::CustomAttributePanickedHelp { message }
                            }),
                        })
                    })
            });
        }
        let server = proc_macro_server::Rustc::new(ecx);
        self.client.run2(&strategy, server, annotation, annotated, proc_macro_backtrace).map_err(
            |e| {
                ecx.dcx().emit_err(diagnostics::CustomAttributePanicked {
                    span,
                    message: e
                        .into_string()
                        .map(|message| diagnostics::CustomAttributePanickedHelp { message }),
                })
            },
        )
    }
}

pub struct DeriveProcMacro {
    pub client: DeriveClient,
}

impl MultiItemModifier for DeriveProcMacro {
    fn expand(
        &self,
        ecx: &mut ExtCtxt<'_>,
        span: Span,
        _meta_item: &ast::MetaItem,
        item: Annotatable,
        _is_derive_const: bool,
    ) -> ExpandResult<Vec<Annotatable>, Annotatable> {
        let _timer = record_expand_proc_macro(ecx, "expand_derive_proc_macro_outer", span);

        // We need special handling for statement items
        // (e.g. `fn foo() { #[derive(Debug)] struct Bar; }`)
        let is_stmt = matches!(item, Annotatable::Stmt(..));

        let input = item.to_tokens();

        let invoc_id = ecx.current_expansion.id;

        let res = if ecx.sess.opts.incremental.is_some()
            && ecx.sess.opts.unstable_opts.cache_proc_macros
        {
            (*EXPAND_DERIVE_MACRO_CACHED)(invoc_id, input, ecx, self.client)
        } else if ecx.sess.opts.unstable_opts.jit_proc_macro_cache
            && std::env::var("CARGO_JIT_UNSAFE_PROCMACRO_CACHE").as_deref() == Ok("1")
        {
            let key = format!(
                "{:?}:{}",
                ecx.expansion_descr(),
                rustc_ast_pretty::pprust::tts_to_string(&input)
            );
            try_cached_proc_macro(ecx, 3, &key, span, |ecx| {
                expand_derive_macro(invoc_id, input, ecx, self.client)
            })
        } else {
            expand_derive_macro(invoc_id, input, ecx, self.client)
        };

        let Ok(output) = res else {
            // error will already have been emitted
            return ExpandResult::Ready(vec![]);
        };

        let error_count_before = ecx.dcx().err_count();
        let mut parser = Parser::new(&ecx.sess.psess, output, Some("proc-macro derive"));
        let mut items = vec![];

        loop {
            match parser.parse_item(
                ForceCollect::No,
                if is_stmt { AllowConstBlockItems::No } else { AllowConstBlockItems::Yes },
            ) {
                Ok(None) => break,
                Ok(Some(item)) => {
                    if is_stmt {
                        items.push(Annotatable::Stmt(Box::new(ecx.stmt_item(span, item))));
                    } else {
                        items.push(Annotatable::Item(item));
                    }
                }
                Err(err) => {
                    err.emit();
                    break;
                }
            }
        }

        // fail if there have been errors emitted
        if ecx.dcx().err_count() > error_count_before {
            ecx.dcx().emit_err(diagnostics::ProcMacroDeriveTokens { span });
        }

        ExpandResult::Ready(items)
    }
}

type DeriveClient = pm::bridge::client::Client;

pub fn expand_derive_macro(
    invoc_id: LocalExpnId,
    input: TokenStream,
    ecx: &mut ExtCtxt<'_>,
    client: DeriveClient,
) -> Result<TokenStream, ()> {
    let _timer =
        ecx.sess.prof.generic_activity_with_arg_recorder("expand_proc_macro", |recorder| {
            let invoc_expn_data = invoc_id.expn_data();
            let span = invoc_expn_data.call_site;
            let event_arg = invoc_expn_data.kind.descr();
            recorder.record_arg_with_span(ecx.sess.source_map(), event_arg, span);
        });

    let proc_macro_backtrace = ecx.ecfg.proc_macro_backtrace;
    let strategy = exec_strategy(ecx.sess);
    let server = proc_macro_server::Rustc::new(ecx);

    match client.run1(&strategy, server, input, proc_macro_backtrace) {
        Ok(stream) => Ok(stream),
        Err(e) => {
            let invoc_expn_data = invoc_id.expn_data();
            let span = invoc_expn_data.call_site;
            ecx.dcx().emit_err({
                diagnostics::ProcMacroDerivePanicked {
                    span,
                    message: e
                        .into_string()
                        .map(|message| diagnostics::ProcMacroDerivePanickedHelp { message }),
                }
            });
            Err(())
        }
    }
}

pub static EXPAND_DERIVE_MACRO_CACHED: AtomicRef<
    fn(LocalExpnId, TokenStream, &mut ExtCtxt<'_>, DeriveClient) -> Result<TokenStream, ()>,
> = AtomicRef::new(
    &(|_, _, _: &mut ExtCtxt<'_>, _| -> Result<_, _> {
        panic!(
            "`EXPAND_DERIVE_MACRO_CACHED` callback was not setup; it must be set in `rustc_interface::callbacks`"
        )
    } as _),
);
