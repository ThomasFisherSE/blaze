//! The builtin attribute `#[alloc_error_handler]` (core/src/macros/mod.rs: `#[rustc_builtin_macro]
//! pub macro alloc_error_handler($item:item)`), written token to token as rustc's
//! `alloc_error_handler` expansion writes it (rustc_builtin_macros alloc_error_handler.rs): the
//! fn as written, then beside it an anonymous constant holding the symbol alloc's
//! `__rust_alloc_error_handler` calls when a crate has one (library/alloc/src/alloc.rs, the
//! comment at the `unsafe extern "Rust"` block: "it to call `__rg_oom` if there is a
//! `#[alloc_error_handler]`"):
//!
//! ```text
//! const _: () = {
//!     #[rustc_std_internal_symbol]
//!     unsafe fn __rg_oom(size: usize, align: usize) -> ! {
//!         unsafe { handler($crate::alloc::Layout::from_size_align_unchecked(size, align)) }
//!     }
//! };
//! ```
//!
//! The pinned std has one, `std::alloc::rust_oom`: refused, the fn was missing from std's names.
//! What the expansion writes is def-site ([`Transparency::Opaque`]): its `$crate` is core, where
//! the macro is defined, and its parameter names cannot meet the user's. The handler's name is
//! the item's own token ([`TokenOrigin::Input`]), so it names the fn where it is written.

use crate::{
    error::ExpandError,
    expand::Out,
    expansion::{Diagnostic, TokenOrigin},
    tokens::{Delim, Raw, Spacing, TokenKind, TokenStream, Transparency, index},
};

/// What the expansion writes: def-site.
const MADE: Transparency = Transparency::Opaque;

/// rustc's words for an item that is no fn.
const NOT_FN: &str = "alloc_error_handler must be a function";

/// rustc's words for `#[alloc_error_handler(..)]` or `#[alloc_error_handler = ..]`.
const TAKES_NO_ARGS: &str = "malformed `alloc_error_handler` attribute input";

/// Expands `#[alloc_error_handler]` on the item in `out`.
pub(crate) fn expand(out: &mut Out<'_, '_>) -> Result<(), ExpandError> {
    let input = out.call.input();
    if out.call.attr_args().is_some() {
        return refuse(out, TAKES_NO_ARGS, None);
    }
    let Some(name) = fn_name(input) else {
        let at = (!input.tokens().is_empty()).then_some(TokenOrigin::Input(0));
        return refuse(out, NOT_FN, at);
    };
    for (at, token) in input.tokens().iter().enumerate() {
        out.push(token.kind, input.text_of(token), TokenOrigin::Input(index(at)))?;
    }
    out.made_code("const _: () = { #[rustc_std_internal_symbol] unsafe fn __rg_oom(size: usize, align: usize) -> ! { unsafe {", MADE)?;
    let token = &input.tokens()[name];
    out.push(token.kind.with_spacing(Spacing::Alone), input.text_of(token), TokenOrigin::Input(index(name)))?;
    out.made_code("($crate::alloc::Layout::from_size_align_unchecked(size, align)) } } };", MADE)?;
    Ok(())
}

/// The index of the fn's name in `item`: past outer attributes, a visibility and the fn's
/// qualifiers (`const`, `async`, `unsafe`, `safe`, `extern` with its ABI), `fn`, then the name.
/// `None` when the item is no fn.
fn fn_name(item: &TokenStream<'_>) -> Option<usize> {
    let tokens = item.tokens();
    let kind = |at: usize| tokens.get(at).map(|t| t.kind);
    let word = |at: usize, want: &str| {
        matches!(kind(at), Some(TokenKind::Ident { raw: Raw::No, .. })) && item.text_at(at) == want
    };
    let mut at = 0;
    // A `$item` a declarative macro passed on is wrapped in an invisible group.
    while matches!(kind(at), Some(TokenKind::Open(Delim::Invisible))) {
        at += 1;
    }
    while matches!(kind(at), Some(TokenKind::Punct { char: '#', .. }))
        && matches!(kind(at + 1), Some(TokenKind::Open(Delim::Bracket)))
    {
        at = item.close_of(at + 1)? + 1;
    }
    if word(at, "pub") {
        at += 1;
        if matches!(kind(at), Some(TokenKind::Open(Delim::Paren))) {
            at = item.close_of(at)? + 1;
        }
    }
    loop {
        if ["const", "async", "unsafe", "safe"].iter().any(|q| word(at, q)) {
            at += 1;
        } else if word(at, "extern") {
            at += 1;
            if matches!(kind(at), Some(TokenKind::Literal { .. })) {
                at += 1;
            }
        } else {
            break;
        }
    }
    if !word(at, "fn") {
        return None;
    }
    let name = at + 1;
    matches!(kind(name), Some(TokenKind::Ident { .. })).then_some(name)
}

/// The attribute's error, `message`; it makes nothing else.
fn refuse(out: &mut Out<'_, '_>, message: &str, at: Option<TokenOrigin>) -> Result<(), ExpandError> {
    let message = out.note(message)?;
    out.diagnose(Diagnostic::Builtin { message, at });
    Ok(())
}
