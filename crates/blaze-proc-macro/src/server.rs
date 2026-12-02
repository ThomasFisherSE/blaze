//! blaze's server of the pinned `proc_macro` bridge: the state one expansion's requests are
//! answered from, a sans-IO state machine. The driver ([`crate::host`]) hands it each request's
//! bytes and the module's output; it never touches the module, the clock or the disk.
//!
//! A token stream is flat, as blaze-expand's is: a group is its opening token, its tokens and
//! its closing token, so no walk here recurses. Each stream the client holds is a handle into
//! [`Server::streams`]; an owned handle the client passes back is taken out, as rustc's server
//! does.
//!
//! A span is a handle into [`Server::spans`]: where it points (a token of the call's input or
//! of its attribute's arguments, the call site, or the definition site), which part of that it
//! covers (all of it, or the empty span `start` or `end` makes), and whose hygiene it has. No
//! span holds a position in a file: a position is asked of the call only when the macro asks
//! (rule 71: absolute positions are filled in late, at the one site that needs them, and are an
//! input of that one record). The call site's (`call_site`, `mixed_site`: rustc's locations of
//! both are the call's) `line` and `column` are counted from [`ProcCall::written`], its `file`
//! is [`ProcCall::file`] and its `local_file` where the macro's sandbox serves that file
//! ([`crate::sandbox::served_file`]); each answer is recorded as a read of the run
//! ([`Server::asked`]), so a kept answer is taken for a call only where it is answered the
//! same, and an expansion that asks nothing of its place keeps item-relative inputs alone.
//! `file` of a token written in the file holding the call answers that file too. What is not
//! placed is refused by name, never answered with a made-up place ([`ServerError::Unplaced`]):
//! a token's line or column (tokens carry no place yet), the end of the call site, `def_site`
//! (the macro's own definition), and `byte_range`. `source_text` prints the tokens it covers.
//! The output's spans become [`TokenOrigin`]s: the input's token for a span of the input,
//! [`TokenOrigin::Made`] of the site's transparency for `call_site` (transparent),
//! `mixed_site` (semi-opaque) and `def_site` (opaque). `resolved_at` keeps the location of one
//! span and the hygiene of the other, and the hygiene is what the origin follows.

use std::alloc::Global;

use blaze_expand::{
    Ctx, Delim, Edition, HostError, LitKind, ProcCall, ProcDiagnostic, ProcKind, ProcLevel, ProcLimit, Produced, Raw, Reads,
    Spacing, Text, TokenKind, TokenOrigin, TokenStream, Transparency, Unplaced, lex,
};
use blaze_own::{AVec, Alloc};

use crate::{
    protocol::Method,
    wire::{Malformed, Reader, Writer},
};

/// The most tokens the streams of one expansion hold together, the most bytes of symbol text,
/// spans and live handles: an expansion past one is stopped by [`ProcLimit::Output`].
#[derive(Clone, Copy, Debug)]
pub struct ServerLimits {
    pub tokens: usize,
    pub text: usize,
    pub spans: usize,
    pub handles: usize,
}

impl ServerLimits {
    /// Far past what serde's, clap's or `sol!`'s largest expansions in tempo make (each under a
    /// million tokens), and small enough that a runaway module stops before it fills memory.
    pub const STANDARD: ServerLimits =
        ServerLimits { tokens: 1 << 24, text: 1 << 28, spans: 1 << 24, handles: 1 << 22 };
}

/// Why the server stopped an expansion: the module sent what no client of the pinned bridge
/// sends, or went past a limit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ServerError {
    /// A request the bridge never sends, in `method`.
    Malformed { method: Option<Method>, what: Malformed },
    /// A request tag past the bridge's methods.
    NoSuchMethod(u8),
    /// A handle the server never gave, or gave and took back.
    NoSuchStream { method: Method, handle: u32 },
    NoSuchSpan { method: Method, handle: u32 },
    /// A `Punct` whose character is not one rustc's lexer makes.
    BadPunct(u8),
    /// A limit of [`ServerLimits`].
    Limit(ProcLimit),
    /// Bytes after a request's last argument.
    Trailing { method: Method },
    /// A question about where a span sits in its file (`line`, `column`, `file`, `local_file`,
    /// `byte_range`) of a span blaze does not place: `why`. Never a made-up place (rule 3).
    Unplaced { method: Method, why: NotPlaced },
    /// `file` of a call whose file the host does not answer (a toolchain crate's, a host told
    /// no file): `why`, as the host gave it. No path is made up (rule 3).
    FileUnknown { why: HostError },
    /// `file` of a token an expansion made (no root context): its file is where the macro
    /// that wrote it is defined, which the server is not told.
    FileOfMadeToken,
    /// Attribute arguments given to a call of `kind`, which takes none.
    ArgumentsOnNonAttribute { kind: ProcKind },
}

impl std::fmt::Display for ServerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ServerError::Malformed { method: Some(method), what } => {
                write!(f, "sent `{}` {what}", method.name())
            }
            ServerError::Malformed { method: None, what } => write!(f, "gave as its output {what}"),
            ServerError::NoSuchMethod(tag) => write!(f, "sent the request tag {tag}, which no method of the pinned bridge has"),
            ServerError::NoSuchStream { method, handle } => {
                write!(f, "passed `{}` the token stream {handle}, which it does not hold", method.name())
            }
            ServerError::NoSuchSpan { method, handle } => {
                write!(f, "passed `{}` the span {handle}, which the server never gave", method.name())
            }
            ServerError::BadPunct(ch) => write!(f, "made a `Punct` of the byte {ch}, which is no punctuation"),
            ServerError::Limit(limit) => write!(f, "went past its {limit:?} limit"),
            ServerError::Trailing { method } => write!(f, "sent `{}` bytes after its last argument", method.name()),
            ServerError::Unplaced { method, why } => {
                write!(f, "asked `{}` {why}, which blaze does not answer: no place is made up (rule 3)", method.name())
            }
            ServerError::FileUnknown { why } => {
                write!(f, "asked `span_file` of a call whose file the host does not answer ({why}): no path is made up (rule 3)")
            }
            ServerError::FileOfMadeToken => write!(
                f,
                "asked `span_file` of a token a macro wrote, which blaze does not answer: its file is where that macro is defined, which is not told to the macro"
            ),
            ServerError::ArgumentsOnNonAttribute { kind } => write!(f, "was given attribute arguments on a {kind:?} call, which takes none"),
        }
    }
}

/// A symbol: a range of [`Server::text`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Sym {
    at: u32,
    len: u32,
}

/// A span handle, nonzero.
type SpanId = u32;

/// One token of a server stream.
#[derive(Clone, Copy, Debug)]
enum Tok {
    /// A group's opening, with its three spans.
    Open { delim: Delim, open: SpanId, close: SpanId, entire: SpanId },
    Close { delim: Delim },
    Ident { sym: Sym, raw: bool, span: SpanId },
    Punct { ch: u8, joint: bool, span: SpanId },
    Literal { kind: LitKind, sym: Sym, suffix: Option<Sym>, span: SpanId },
}

/// Why a position of a span is not answered ([`ServerError::Unplaced`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NotPlaced {
    /// A token of the call's input or attribute arguments: a token carries no place in its
    /// file yet, so its line, column and byte range are not known (its `file` is).
    Token,
    /// The end of the call site (`Span::end`): where the call's text ends is not told to the
    /// server, only where it starts.
    SiteEnd,
    /// `def_site`: the macro's own definition, in the proc-macro crate, is not told to the macro.
    DefSite,
    /// The call site of a call the host does not place ([`ProcCall::written`]).
    Call(Unplaced),
    /// `byte_range` (unstable `proc_macro_span`): no span's byte offsets in its file are
    /// answered.
    Bytes,
}

impl std::fmt::Display for NotPlaced {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NotPlaced::Token => f.write_str("of a token of its input (blaze places only the call site's line and column)"),
            NotPlaced::SiteEnd => f.write_str("of the end of the call site (`Span::end`): blaze places where a call starts, not where it ends"),
            NotPlaced::DefSite => f.write_str("of `Span::def_site`, the macro's own definition, which is not told to the macro"),
            NotPlaced::Call(why) => write!(f, "of the call site: {why}"),
            NotPlaced::Bytes => f.write_str("(a span's byte offsets in its file)"),
        }
    }
}

/// Where a span points.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Place {
    /// Tokens `lo..=hi` of the call's input.
    Input { lo: u32, hi: u32 },
    /// Of the attribute's arguments.
    Attr { lo: u32, hi: u32 },
    /// The call: `call_site`'s location, and `mixed_site`'s (rustc: "location the same as
    /// call_site").
    CallSite,
    /// The macro's definition: `def_site`'s location.
    DefSite,
}

/// What part of its place a span covers: rustc's `start` and `end` make the empty span just
/// before or just after it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Cover {
    Whole,
    Before,
    After,
}

/// A span: where it points, what part of it, and the origin a token of it gets.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct SpanData {
    place: Place,
    cover: Cover,
    hygiene: TokenOrigin,
}

/// Which positions of the call a run asked: the driver records each as a read of the run
/// (host.rs, sandbox.rs [`crate::sandbox::CALL_FILE`] and its siblings), so a kept answer is
/// taken only for a call where each is answered the same.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Asked {
    pub file: bool,
    pub line: bool,
    pub column: bool,
    pub local_file: bool,
    /// The call site's `file` or `local_file`: answered because the call is written in its
    /// file ([`crate::sandbox::CALL_SITE`]).
    pub site: bool,
}

/// The fixed handles of [`ExpnGlobals`](crate::protocol): `def_site`, `call_site`,
/// `mixed_site`.
const DEF_SITE: SpanId = 1;
const CALL_SITE: SpanId = 2;
const MIXED_SITE: SpanId = 3;

/// A diagnostic the macro emitted: its level, its message's range in `diag_text`, its first
/// span.
#[derive(Clone, Copy, Debug)]
struct Diag {
    level: ProcLevel,
    message: (u32, u32),
    span: Option<SpanId>,
}

/// What the module's run gave.
#[derive(Debug)]
pub enum Outcome {
    /// The stream of this handle; `None` for the empty stream (`proc_macro::TokenStream`
    /// holds an `Option` of the bridge's, and its encoding is that `Option`'s).
    Tokens(Option<u32>),
    /// A panic, with its message.
    Panicked(String),
}

/// What a `track_*` call told the server: the driver records each as a read.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Tracked {
    Env(String),
    Path(String),
}

/// One expansion's server.
pub struct Server {
    edition: Edition,
    limits: ServerLimits,
    /// Streams by handle - 1; `None` once taken back.
    streams: Vec<Option<Vec<Tok, Global>>, Global>,
    live: usize,
    tokens: usize,
    /// Spans by handle - 1.
    spans: Vec<SpanData, Global>,
    text: Vec<u8, Global>,
    /// The call's input and attribute arguments, as the first streams' tokens: what
    /// `source_text` prints.
    input: Vec<Tok, Global>,
    attr: Vec<Tok, Global>,
    diags: Vec<Diag, Global>,
    diag_text: Vec<u8, Global>,
    pub(crate) tracked: Vec<Tracked, Global>,
    /// The call's file as the host shows it ([`ProcCall::file`]), a range of `text`, or why
    /// the host does not answer it.
    file: Result<Sym, HostError>,
    /// Whether each token of the input, and of the attribute's arguments, was written in the
    /// file holding the call: a root context, no expansion made it. Only such a token's
    /// `file` is the call's.
    written_input: AVec<'static, bool>,
    written_attr: AVec<'static, bool>,
    /// The call site's line and column ([`ProcCall::written`], counted here once, when the
    /// call runs), or why the call is not placed.
    site: Result<(u32, u32), Unplaced>,
    /// Where the macro's sandbox serves the call's file ([`crate::sandbox::served_file`]): what
    /// `local_file` answers, a range of `text`; `None` when it is not served.
    served: Option<Sym>,
    /// Which positions were answered: the driver records each as a read of the run.
    pub(crate) asked: Asked,
    /// Requests answered: the expansion's span says how many.
    pub requests: u64,
    /// The allocator `ts_from_str` lexes in: the runner's scratch.
    scratch: Alloc<'static>,
}

fn origin_byte(origin: TokenOrigin) -> u8 {
    match origin {
        TokenOrigin::Input(_) => 0,
        TokenOrigin::AttrArgs(_) => 1,
        TokenOrigin::Def(_) | TokenOrigin::Params(_) => 2,
        TokenOrigin::Made(_) => 3,
    }
}

fn delim_tag(delim: Delim) -> u8 {
    match delim {
        Delim::Paren => 0,
        Delim::Brace => 1,
        Delim::Bracket => 2,
        Delim::Invisible => 3,
    }
}

fn delim_of(tag: u8) -> Result<Delim, Malformed> {
    Ok(match tag {
        0 => Delim::Paren,
        1 => Delim::Brace,
        2 => Delim::Bracket,
        3 => Delim::Invisible,
        other => return Err(Malformed::Tag("the Delimiter tag", other)),
    })
}

fn lit_write(w: &mut Writer<'_>, kind: LitKind) {
    match kind {
        LitKind::Byte => w.u8(0),
        LitKind::Char => w.u8(1),
        LitKind::Integer => w.u8(2),
        LitKind::Float => w.u8(3),
        LitKind::Str => w.u8(4),
        LitKind::StrRaw(n) => {
            w.u8(5);
            w.u8(n);
        }
        LitKind::ByteStr => w.u8(6),
        LitKind::ByteStrRaw(n) => {
            w.u8(7);
            w.u8(n);
        }
        LitKind::CStr => w.u8(8),
        LitKind::CStrRaw(n) => {
            w.u8(9);
            w.u8(n);
        }
        LitKind::Err => w.u8(10),
    }
}

fn lit_read(r: &mut Reader<'_>) -> Result<LitKind, Malformed> {
    Ok(match r.u8()? {
        0 => LitKind::Byte,
        1 => LitKind::Char,
        2 => LitKind::Integer,
        3 => LitKind::Float,
        4 => LitKind::Str,
        5 => LitKind::StrRaw(r.u8()?),
        6 => LitKind::ByteStr,
        7 => LitKind::ByteStrRaw(r.u8()?),
        8 => LitKind::CStr,
        9 => LitKind::CStrRaw(r.u8()?),
        10 => LitKind::Err,
        other => return Err(Malformed::Tag("the LitKind tag", other)),
    })
}

fn level_of(tag: u8) -> Result<ProcLevel, Malformed> {
    Ok(match tag {
        0 => ProcLevel::Error,
        1 => ProcLevel::Warning,
        2 => ProcLevel::Note,
        3 => ProcLevel::Help,
        other => return Err(Malformed::Tag("the Level tag", other)),
    })
}

/// The punctuation rustc's lexer makes one `Punct` of.
fn is_punct(ch: u8) -> bool {
    b"=<>!~+-*/%^&|@.,;:#$?'".contains(&ch)
}

/// Appends `text`'s source form of a literal: its quotes and prefix around the symbol, then the
/// suffix.
fn write_literal(out: &mut String, kind: LitKind, sym: &str, suffix: &str) {
    let hashes = |n: u8| "#".repeat(n as usize);
    match kind {
        LitKind::Byte => out.push_str(&format!("b'{sym}'")),
        LitKind::Char => out.push_str(&format!("'{sym}'")),
        LitKind::Integer | LitKind::Float | LitKind::Err => out.push_str(sym),
        LitKind::Str => out.push_str(&format!("\"{sym}\"")),
        LitKind::StrRaw(n) => out.push_str(&format!("r{0}\"{sym}\"{0}", hashes(n))),
        LitKind::ByteStr => out.push_str(&format!("b\"{sym}\"")),
        LitKind::ByteStrRaw(n) => out.push_str(&format!("br{0}\"{sym}\"{0}", hashes(n))),
        LitKind::CStr => out.push_str(&format!("c\"{sym}\"")),
        LitKind::CStrRaw(n) => out.push_str(&format!("cr{0}\"{sym}\"{0}", hashes(n))),
    }
    out.push_str(suffix);
}

impl Server {
    /// The server of one call of `edition`, and the bytes the client is run on
    /// (`ExpnGlobals` and the input's handles) written to `run_input`. The streams served
    /// follow the call's kind: an attribute macro always gets two, `(arguments, item)`, as
    /// rustc passes them, so `#[m]` gets empty arguments, never none (its client reads a
    /// handle for each); a derive or a fn-like macro gets its one input. `served`: where the
    /// macro's sandbox serves the call's file ([`crate::sandbox::served_file`]), what
    /// `local_file` answers.
    pub fn new(
        edition: Edition,
        limits: ServerLimits,
        call: &ProcCall<'_>,
        served: Option<&str>,
        scratch: Alloc<'static>,
        run_input: &mut Vec<u8>,
    ) -> Result<Server, ServerError> {
        let empty = TokenStream::new_in(scratch);
        let input = call.input;
        let attr = match call.kind {
            ProcKind::Attr => Some(call.attr_args.unwrap_or(&empty)),
            ProcKind::FnLike | ProcKind::Derive => match call.attr_args {
                None => None,
                Some(_) => return Err(ServerError::ArgumentsOnNonAttribute { kind: call.kind }),
            },
        };
        // The call's file is the text's first symbol: a path past the text limit stops the
        // expansion as any symbol past it does.
        let mut text = Vec::new_in(Global);
        let file = match call.file {
            Ok(file) if file.len() > limits.text => return Err(ServerError::Limit(ProcLimit::Output)),
            Ok(file) => {
                text.extend_from_slice(file.as_bytes());
                Ok(Sym { at: 0, len: file.len() as u32 })
            }
            Err(why) => Err(why),
        };
        let served = match served {
            Some(path) if text.len() + path.len() > limits.text => return Err(ServerError::Limit(ProcLimit::Output)),
            Some(path) => {
                let at = text.len() as u32;
                text.extend_from_slice(path.as_bytes());
                Some(Sym { at, len: path.len() as u32 })
            }
            None => None,
        };
        // Counted once, here: a run is far dearer than one pass over the text before the call.
        // A place inside a character counts nothing: refused as no place.
        let site = call.written.and_then(|at| at.line().zip(at.column()).ok_or(Unplaced::NoPlace));
        let written = |stream: &TokenStream<'_>| {
            let mut out = AVec::with_capacity_in(stream.tokens().len(), scratch);
            for token in stream.tokens() {
                out.push(token.ctx.root_edition().is_some());
            }
            out
        };
        let (written_input, written_attr) = (written(input), attr.map_or_else(|| AVec::new_in(scratch), written));
        let mut server = Server {
            edition,
            limits,
            streams: Vec::new_in(Global),
            live: 0,
            tokens: 0,
            spans: Vec::new_in(Global),
            text,
            input: Vec::new_in(Global),
            attr: Vec::new_in(Global),
            diags: Vec::new_in(Global),
            diag_text: Vec::new_in(Global),
            tracked: Vec::new_in(Global),
            file,
            written_input,
            written_attr,
            site,
            served,
            asked: Asked::default(),
            requests: 0,
            scratch,
        };
        let at = |place, t| SpanData { place, cover: Cover::Whole, hygiene: TokenOrigin::Made(t) };
        server.spans.extend([
            at(Place::DefSite, Transparency::Opaque),
            at(Place::CallSite, Transparency::Transparent),
            at(Place::CallSite, Transparency::SemiOpaque),
        ]);
        let item = server.import(input, |i| SpanData { place: Place::Input { lo: i, hi: i }, cover: Cover::Whole, hygiene: TokenOrigin::Input(i) })?;
        server.input = item.clone();
        let attr_handle = match attr {
            Some(attr) => {
                let args = server.import(attr, |i| SpanData { place: Place::Attr { lo: i, hi: i }, cover: Cover::Whole, hygiene: TokenOrigin::AttrArgs(i) })?;
                server.attr = args.clone();
                Some(server.hold(args)?)
            }
            None => None,
        };
        let item = server.hold(item)?;
        run_input.clear();
        let mut w = Writer { out: run_input };
        w.handle(DEF_SITE);
        w.handle(CALL_SITE);
        w.handle(MIXED_SITE);
        // `expand2`'s client reads `(attribute, item)`, as rustc passes them.
        if let Some(attr) = attr_handle {
            w.handle(attr);
        }
        w.handle(item);
        Ok(server)
    }

    fn span(&mut self, data: SpanData) -> Result<SpanId, ServerError> {
        if self.spans.len() >= self.limits.spans {
            return Err(ServerError::Limit(ProcLimit::Output));
        }
        self.spans.push(data);
        Ok(self.spans.len() as SpanId)
    }

    fn span_data(&self, method: Method, handle: SpanId) -> Result<SpanData, ServerError> {
        handle
            .checked_sub(1)
            .and_then(|at| self.spans.get(at as usize).copied())
            .ok_or(ServerError::NoSuchSpan { method, handle })
    }

    /// Whether `span` lies in the file holding the call, as `method` (`file`, `local_file`)
    /// asks: a span whose first token was written in it (rustc's `Span::file` of a joined or
    /// resolved span is its first token's place's file), or the call site of a call written
    /// there (an attribute's or a derive's too: its attribute is in that file). A made token's,
    /// `def_site`'s, or the call site of a call an expansion wrote, is refused by name.
    fn in_calls_file(&mut self, method: Method, span: SpanData) -> Result<(), ServerError> {
        let written = match span.place {
            Place::Input { lo, .. } => self.written_input.get(lo as usize) == Some(&true),
            Place::Attr { lo, .. } => self.written_attr.get(lo as usize) == Some(&true),
            Place::CallSite => match self.site {
                Ok(_) | Err(Unplaced::AttrOrDerive) => {
                    self.asked.site = true;
                    true
                }
                Err(why) => return Err(ServerError::Unplaced { method, why: NotPlaced::Call(why) }),
            },
            Place::DefSite => return Err(ServerError::Unplaced { method, why: NotPlaced::DefSite }),
        };
        match written {
            true => Ok(()),
            false => Err(ServerError::FileOfMadeToken),
        }
    }

    /// What `span_file` answers for `span`: the file holding the call, as the host shows it
    /// ([`ProcCall::file`]), for a span in it ([`Server::in_calls_file`]); a call whose file
    /// the host does not answer is refused by name.
    fn file_of(&mut self, method: Method, span: SpanData) -> Result<Sym, ServerError> {
        self.in_calls_file(method, span)?;
        self.file.map_err(|why| ServerError::FileUnknown { why })
    }

    /// The line and column `span` starts at (rustc's `Span::line` and `column`, each from 1,
    /// the column in characters): the call site's, counted from [`ProcCall::written`]. The end
    /// of the call site, `def_site`, a token, and the call site of a call not placed are
    /// refused by name.
    fn line_column(&self, method: Method, span: SpanData) -> Result<(u32, u32), ServerError> {
        let unplaced = |why| ServerError::Unplaced { method, why };
        match (span.place, span.cover) {
            (Place::CallSite, Cover::After) => Err(unplaced(NotPlaced::SiteEnd)),
            (Place::CallSite, Cover::Whole | Cover::Before) => self.site.map_err(|why| unplaced(NotPlaced::Call(why))),
            (Place::DefSite, _) => Err(unplaced(NotPlaced::DefSite)),
            (Place::Input { .. } | Place::Attr { .. }, _) => Err(unplaced(NotPlaced::Token)),
        }
    }

    fn sym(&mut self, text: &str) -> Result<Sym, ServerError> {
        if self.text.len() + text.len() > self.limits.text {
            return Err(ServerError::Limit(ProcLimit::Output));
        }
        let at = self.text.len() as u32;
        self.text.extend_from_slice(text.as_bytes());
        Ok(Sym { at, len: text.len() as u32 })
    }

    fn sym_text(&self, sym: Sym) -> &str {
        // Each symbol is a whole `&str` the server pushed.
        std::str::from_utf8(&self.text[sym.at as usize..(sym.at + sym.len) as usize]).unwrap_or("")
    }

    /// `stream`'s tokens as server tokens, the span of the token at `i` made by `span_of(i)`
    /// (whole groups get a span from their opening to their closing token).
    fn import(&mut self, stream: &TokenStream<'_>, span_of: impl Fn(u32) -> SpanData) -> Result<Vec<Tok, Global>, ServerError> {
        let tokens = stream.tokens();
        let mut out = Vec::with_capacity_in(tokens.len(), Global);
        for (i, token) in tokens.iter().enumerate() {
            let i = i as u32;
            let text = stream.text_of(token);
            let tok = match token.kind {
                TokenKind::Open(delim) => {
                    let close = stream.close_of(i as usize).map_or(i, |it| it as u32);
                    let open = self.span(span_of(i))?;
                    let close_span = self.span(span_of(close))?;
                    let mut entire = span_of(i);
                    entire.place = match entire.place {
                        Place::Input { lo, .. } => Place::Input { lo, hi: close },
                        Place::Attr { lo, .. } => Place::Attr { lo, hi: close },
                        site @ (Place::CallSite | Place::DefSite) => site,
                    };
                    let entire = self.span(entire)?;
                    Tok::Open { delim, open, close: close_span, entire }
                }
                TokenKind::Close(delim) => Tok::Close { delim },
                TokenKind::Ident { raw, .. } => {
                    Tok::Ident { sym: self.sym(text)?, raw: raw == Raw::Yes, span: self.span(span_of(i))? }
                }
                TokenKind::Punct { char, spacing } => {
                    let ch = u8::try_from(char).map_err(|_| ServerError::BadPunct(0))?;
                    Tok::Punct { ch, joint: spacing == Spacing::Joint, span: self.span(span_of(i))? }
                }
                TokenKind::Literal { kind, suffix_len, .. } => {
                    let split = text.len().saturating_sub(suffix_len as usize);
                    let (body, suffix) = text.split_at(split);
                    let sym = self.sym(body)?;
                    let suffix = if suffix.is_empty() { None } else { Some(self.sym(suffix)?) };
                    Tok::Literal { kind, sym, suffix, span: self.span(span_of(i))? }
                }
            };
            out.push(tok);
        }
        Ok(out)
    }

    /// A handle for `toks`.
    fn hold(&mut self, toks: Vec<Tok, Global>) -> Result<u32, ServerError> {
        self.tokens += toks.len();
        if self.tokens > self.limits.tokens || self.live >= self.limits.handles {
            return Err(ServerError::Limit(ProcLimit::Output));
        }
        self.live += 1;
        self.streams.push(Some(toks));
        Ok(self.streams.len() as u32)
    }

    fn take(&mut self, method: Method, handle: u32) -> Result<Vec<Tok, Global>, ServerError> {
        let slot = handle.checked_sub(1).and_then(|at| self.streams.get_mut(at as usize));
        let toks = slot.and_then(Option::take).ok_or(ServerError::NoSuchStream { method, handle })?;
        self.live -= 1;
        self.tokens -= toks.len();
        Ok(toks)
    }

    fn get(&self, method: Method, handle: u32) -> Result<&[Tok], ServerError> {
        handle
            .checked_sub(1)
            .and_then(|at| self.streams.get(at as usize))
            .and_then(Option::as_deref)
            .ok_or(ServerError::NoSuchStream { method, handle })
    }

    /// Answers `request` into `reply` (cleared first).
    pub fn dispatch(&mut self, request: &[u8], reply: &mut Vec<u8>) -> Result<(), ServerError> {
        self.requests += 1;
        reply.clear();
        let mut r = Reader::new(request);
        let tag = r.u8().map_err(|what| ServerError::Malformed { method: None, what })?;
        let method = Method::of(tag).ok_or(ServerError::NoSuchMethod(tag))?;
        let bad = |what| ServerError::Malformed { method: Some(method), what };
        // `Result::<_, PanicMessage>::Ok`: no request of this server fails by panicking.
        reply.push(0);
        let mut w = Writer { out: reply };
        match method {
            Method::TrackEnvVar => {
                let var = r.str().map_err(bad)?.to_owned();
                if r.some().map_err(bad)? {
                    r.str().map_err(bad)?;
                }
                self.tracked.push(Tracked::Env(var));
            }
            Method::TrackPath => {
                let path = r.str().map_err(bad)?.to_owned();
                self.tracked.push(Tracked::Path(path));
            }
            Method::LiteralFromStr => {
                let text = r.str().map_err(bad)?;
                match self.literal_from_str(text)? {
                    Some((kind, sym, suffix)) => {
                        w.ok(true);
                        lit_write(&mut w, kind);
                        w.str(&sym);
                        w.some(suffix.is_some());
                        if let Some(suffix) = &suffix {
                            w.str(suffix);
                        }
                        w.handle(CALL_SITE);
                    }
                    None => {
                        w.ok(false);
                        w.str(&format!("{text:?} is not a literal"));
                    }
                }
            }
            Method::EmitDiagnostic => self.emit(&mut r, method)?,
            Method::TsDrop => {
                let handle = r.handle().map_err(bad)?;
                self.take(method, handle)?;
            }
            Method::TsClone => {
                let handle = r.handle().map_err(bad)?;
                let toks = self.get(method, handle)?.to_vec();
                let held = self.hold(toks)?;
                w.handle(held);
            }
            Method::TsIsEmpty => {
                let handle = r.handle().map_err(bad)?;
                let empty = self.get(method, handle)?.is_empty();
                w.bool(empty);
            }
            Method::TsExpandExpr => {
                // Eager expansion of an expression is not served: `Err(())`, which the client
                // reports to the macro as rustc's own refusal of a non-literal.
                r.handle().map_err(bad)?;
                w.ok(false);
            }
            Method::TsFromStr => {
                let text = r.str().map_err(bad)?;
                match self.from_str(text)? {
                    Some(toks) => {
                        let held = self.hold(toks)?;
                        w.ok(true);
                        w.handle(held);
                    }
                    None => {
                        w.ok(false);
                        w.str("cannot parse string into token stream");
                    }
                }
            }
            Method::TsToString => {
                let handle = r.handle().map_err(bad)?;
                let text = self.print(self.get(method, handle)?);
                w.str(&text);
            }
            Method::TsFromTokenTree => {
                let mut toks = Vec::new_in(Global);
                self.read_tree(&mut r, method, &mut toks)?;
                let held = self.hold(toks)?;
                w.handle(held);
            }
            Method::TsConcatTrees => {
                let mut toks = self.read_base(&mut r, method)?;
                let count = r.count().map_err(bad)?;
                for _ in 0..count {
                    self.read_tree(&mut r, method, &mut toks)?;
                }
                let held = self.hold(toks)?;
                w.handle(held);
            }
            Method::TsConcatStreams => {
                let mut toks = self.read_base(&mut r, method)?;
                let count = r.count().map_err(bad)?;
                for _ in 0..count {
                    let handle = r.handle().map_err(bad)?;
                    toks.extend(self.take(method, handle)?);
                }
                let held = self.hold(toks)?;
                w.handle(held);
            }
            Method::TsIntoTrees => {
                let handle = r.handle().map_err(bad)?;
                let toks = self.take(method, handle)?;
                self.write_trees(&toks, w.out)?;
            }
            Method::SpanDebug => {
                let span = self.span_data(method, r.handle().map_err(bad)?)?;
                let text = match span.place {
                    Place::Input { lo, hi } => format!("#{} input {lo}..={hi}", origin_byte(span.hygiene)),
                    Place::Attr { lo, hi } => format!("#{} attribute {lo}..={hi}", origin_byte(span.hygiene)),
                    Place::CallSite => format!("#{} call site", origin_byte(span.hygiene)),
                    Place::DefSite => format!("#{} def site", origin_byte(span.hygiene)),
                };
                w.str(&text);
            }
            Method::SpanParent => {
                self.span_data(method, r.handle().map_err(bad)?)?;
                w.some(false);
            }
            Method::SpanSource => {
                let handle = r.handle().map_err(bad)?;
                self.span_data(method, handle)?;
                w.handle(handle);
            }
            Method::SpanStart | Method::SpanEnd => {
                // The empty span just before (`start`) or after (`end`) the span: an empty span
                // stays itself (rustc: `span.shrink_to_lo()`, `shrink_to_hi()`).
                let span = self.span_data(method, r.handle().map_err(bad)?)?;
                let cover = match (method, span.cover) {
                    (Method::SpanStart, Cover::After) | (Method::SpanEnd, Cover::Whole | Cover::After) => Cover::After,
                    _ => Cover::Before,
                };
                let edge = self.span(SpanData { cover, ..span })?;
                w.handle(edge);
            }
            Method::SpanFile => {
                // The file holding the call (turso_macros' `get_caller_file` asks it of its
                // input's first token, bevy_scene_macros' `bsn!` of `call_site`): a read of
                // the run, not of the item's place in the file.
                let span = self.span_data(method, r.handle().map_err(bad)?)?;
                let file = self.file_of(method, span)?;
                self.asked.file = true;
                w.str(self.sym_text(file));
            }
            Method::SpanLocalFile => {
                // Where the macro opens that file: its sandbox's path of it (the macro's whole
                // file system is the sandbox's), under its `CARGO_MANIFEST_DIR`'s root, never a
                // path of this machine (rule 25). A read of the run of its own.
                let span = self.span_data(method, r.handle().map_err(bad)?)?;
                self.in_calls_file(method, span)?;
                let served = self.served.ok_or(ServerError::Unplaced { method, why: NotPlaced::Call(Unplaced::NoPlace) })?;
                self.asked.local_file = true;
                w.some(true);
                w.str(self.sym_text(served));
            }
            Method::SpanLine | Method::SpanColumn => {
                // The call site's line or column: an absolute position, so a read of the run
                // (rule 71), recorded only when asked. A token's is not placed yet.
                let span = self.span_data(method, r.handle().map_err(bad)?)?;
                let (line, column) = self.line_column(method, span)?;
                let number = match method {
                    Method::SpanLine => {
                        self.asked.line = true;
                        line
                    }
                    _ => {
                        self.asked.column = true;
                        column
                    }
                };
                w.usize(u64::from(number));
            }
            Method::SpanByteRange => {
                self.span_data(method, r.handle().map_err(bad)?)?;
                return Err(ServerError::Unplaced { method, why: NotPlaced::Bytes });
            }
            Method::SpanJoin => {
                let a = r.handle().map_err(bad)?;
                let b = r.handle().map_err(bad)?;
                let (da, db) = (self.span_data(method, a)?, self.span_data(method, b)?);
                let place = match (da.place, db.place) {
                    (Place::Input { lo, hi }, Place::Input { lo: lo2, hi: hi2 }) => {
                        Some(Place::Input { lo: lo.min(lo2), hi: hi.max(hi2) })
                    }
                    (Place::Attr { lo, hi }, Place::Attr { lo: lo2, hi: hi2 }) => {
                        Some(Place::Attr { lo: lo.min(lo2), hi: hi.max(hi2) })
                    }
                    (Place::CallSite, Place::CallSite) => Some(Place::CallSite),
                    (Place::DefSite, Place::DefSite) => Some(Place::DefSite),
                    _ => None,
                };
                match place {
                    Some(place) => {
                        let joined = self.span(SpanData { place, cover: Cover::Whole, hygiene: da.hygiene })?;
                        w.some(true);
                        w.handle(joined);
                    }
                    None => w.some(false),
                }
            }
            Method::SpanSubspan => {
                self.span_data(method, r.handle().map_err(bad)?)?;
                r.bound().map_err(bad)?;
                r.bound().map_err(bad)?;
                w.some(false);
            }
            Method::SpanResolvedAt => {
                let a = self.span_data(method, r.handle().map_err(bad)?)?;
                let at = self.span_data(method, r.handle().map_err(bad)?)?;
                let span = self.span(SpanData { hygiene: at.hygiene, ..a })?;
                w.handle(span);
            }
            Method::SpanSourceText => {
                let span = self.span_data(method, r.handle().map_err(bad)?)?;
                let range = match span.place {
                    Place::Input { lo, hi } => Some((&self.input, lo, hi)),
                    Place::Attr { lo, hi } => Some((&self.attr, lo, hi)),
                    Place::CallSite | Place::DefSite => None,
                };
                match range.and_then(|(toks, lo, hi)| toks.get(lo as usize..=hi as usize)) {
                    // An empty span (`start`, `end`) of written source covers no text.
                    Some(_) if span.cover != Cover::Whole => {
                        w.some(true);
                        w.str("");
                    }
                    Some(toks) => {
                        let text = self.print(toks);
                        w.some(true);
                        w.str(&text);
                    }
                    None => w.some(false),
                }
            }
            Method::SpanSaveSpan => {
                let handle = r.handle().map_err(bad)?;
                self.span_data(method, handle)?;
                w.usize(u64::from(handle));
            }
            Method::SpanRecoverProcMacroSpan => {
                let id = r.usize().map_err(bad)?;
                let handle = u32::try_from(id).map_err(|_| ServerError::NoSuchSpan { method, handle: 0 })?;
                self.span_data(method, handle)?;
                w.handle(handle);
            }
            Method::SymbolNormalizeAndValidateIdent => {
                let text = r.str().map_err(bad)?;
                if self.is_ident(text) {
                    w.ok(true);
                    w.str(text);
                } else {
                    w.ok(false);
                }
            }
        }
        if !r.is_empty() {
            return Err(ServerError::Trailing { method });
        }
        Ok(())
    }

    /// `Option<TokenStream>`: the base's tokens, taken, or none.
    fn read_base(&mut self, r: &mut Reader<'_>, method: Method) -> Result<Vec<Tok, Global>, ServerError> {
        let bad = |what| ServerError::Malformed { method: Some(method), what };
        if r.some().map_err(bad)? {
            let handle = r.handle().map_err(bad)?;
            self.take(method, handle)
        } else {
            Ok(Vec::new_in(Global))
        }
    }

    /// One `TokenTree`, its group's stream taken, appended to `out` flat.
    fn read_tree(&mut self, r: &mut Reader<'_>, method: Method, out: &mut Vec<Tok, Global>) -> Result<(), ServerError> {
        let bad = |what| ServerError::Malformed { method: Some(method), what };
        match r.u8().map_err(bad)? {
            0 => {
                let delim = delim_of(r.u8().map_err(bad)?).map_err(bad)?;
                let inner = self.read_base(r, method)?;
                let open = r.handle().map_err(bad)?;
                let close = r.handle().map_err(bad)?;
                let entire = r.handle().map_err(bad)?;
                for span in [open, close, entire] {
                    self.span_data(method, span)?;
                }
                out.push(Tok::Open { delim, open, close, entire });
                out.extend(inner);
                out.push(Tok::Close { delim });
            }
            1 => {
                let ch = r.u8().map_err(bad)?;
                let joint = r.bool().map_err(bad)?;
                let span = r.handle().map_err(bad)?;
                self.span_data(method, span)?;
                if !is_punct(ch) {
                    return Err(ServerError::BadPunct(ch));
                }
                out.push(Tok::Punct { ch, joint, span });
            }
            2 => {
                let text = r.str().map_err(bad)?;
                let sym = self.sym(text)?;
                let raw = match r.u8().map_err(bad)? {
                    0 | 2 => false,
                    1 => true,
                    other => return Err(bad(Malformed::Tag("the IdentKind tag", other))),
                };
                let span = r.handle().map_err(bad)?;
                self.span_data(method, span)?;
                out.push(Tok::Ident { sym, raw, span });
            }
            3 => {
                let kind = lit_read(r).map_err(bad)?;
                let text = r.str().map_err(bad)?;
                let sym = self.sym(text)?;
                let suffix = if r.some().map_err(bad)? {
                    let text = r.str().map_err(bad)?;
                    Some(self.sym(text)?)
                } else {
                    None
                };
                let span = r.handle().map_err(bad)?;
                self.span_data(method, span)?;
                out.push(Tok::Literal { kind, sym, suffix, span });
            }
            other => return Err(bad(Malformed::Tag("the TokenTree tag", other))),
        }
        Ok(())
    }

    /// `Vec<TokenTree>` of `toks`' top level, each group's inside a new handle.
    fn write_trees(&mut self, toks: &[Tok], out: &mut Vec<u8>) -> Result<(), ServerError> {
        let count_at = out.len();
        Writer { out }.usize(0);
        let mut count = 0u64;
        let mut i = 0;
        while i < toks.len() {
            count += 1;
            match toks[i] {
                Tok::Open { delim, open, close, entire } => {
                    let end = close_index(toks, i);
                    let inner = &toks[i + 1..end];
                    let mut w = Writer { out };
                    w.u8(0);
                    w.u8(delim_tag(delim));
                    if inner.is_empty() {
                        w.some(false);
                    } else {
                        let mut copy = Vec::with_capacity_in(inner.len(), Global);
                        copy.extend_from_slice(inner);
                        let held = self.hold(copy)?;
                        let mut w = Writer { out };
                        w.some(true);
                        w.handle(held);
                    }
                    let mut w = Writer { out };
                    w.handle(open);
                    w.handle(close);
                    w.handle(entire);
                    i = end + 1;
                    continue;
                }
                Tok::Close { .. } => {}
                Tok::Ident { sym, raw, span } => {
                    let mut w = Writer { out };
                    w.u8(2);
                    w.str(self.sym_text(sym));
                    w.u8(u8::from(raw));
                    w.handle(span);
                }
                Tok::Punct { ch, joint, span } => {
                    let mut w = Writer { out };
                    w.u8(1);
                    w.u8(ch);
                    w.bool(joint);
                    w.handle(span);
                }
                Tok::Literal { kind, sym, suffix, span } => {
                    let mut w = Writer { out };
                    w.u8(3);
                    lit_write(&mut w, kind);
                    w.str(self.sym_text(sym));
                    w.some(suffix.is_some());
                    if let Some(suffix) = suffix {
                        w.str(self.sym_text(suffix));
                    }
                    w.handle(span);
                }
            }
            i += 1;
        }
        Writer { out }.set_usize(count_at, count);
        Ok(())
    }

    /// `text` lexed as the edition's tokens, each spanned `call_site`; `None` when it is not
    /// tokens.
    fn from_str(&mut self, text: &str) -> Result<Option<Vec<Tok, Global>>, ServerError> {
        let Ok(stream) = lex(text, self.edition, self.scratch) else { return Ok(None) };
        let mut depth = 0usize;
        for token in stream.tokens() {
            match token.kind {
                TokenKind::Open(_) => depth += 1,
                TokenKind::Close(_) if depth == 0 => return Ok(None),
                TokenKind::Close(_) => depth -= 1,
                TokenKind::Literal { kind: LitKind::Err, .. } => return Ok(None),
                _ => {}
            }
        }
        if depth != 0 {
            return Ok(None);
        }
        let site = SpanData { place: Place::CallSite, cover: Cover::Whole, hygiene: TokenOrigin::Made(Transparency::Transparent) };
        self.import(&stream, |_| site).map(Some)
    }

    /// `text` as one literal (a `-` before a number is part of it, as rustc reads it).
    fn literal_from_str(&mut self, text: &str) -> Result<Option<(LitKind, String, Option<String>)>, ServerError> {
        let Ok(stream) = lex(text, self.edition, self.scratch) else { return Ok(None) };
        let tokens = stream.tokens();
        let (minus, token) = match tokens {
            [token] => ("", token),
            [minus, token] if matches!(minus.kind, TokenKind::Punct { char: '-', .. }) => ("-", token),
            _ => return Ok(None),
        };
        let TokenKind::Literal { kind, suffix_len, .. } = token.kind else { return Ok(None) };
        if kind == LitKind::Err || (!minus.is_empty() && !matches!(kind, LitKind::Integer | LitKind::Float)) {
            return Ok(None);
        }
        let all = stream.text_of(token);
        let (body, suffix) = all.split_at(all.len() - suffix_len as usize);
        Ok(Some((kind, format!("{minus}{body}"), (!suffix.is_empty()).then(|| suffix.to_owned()))))
    }

    fn is_ident(&self, text: &str) -> bool {
        if text == "_" {
            return true;
        }
        let Ok(stream) = lex(text, self.edition, self.scratch) else { return false };
        matches!(stream.tokens(), [token] if matches!(token.kind, TokenKind::Ident { raw: Raw::No, .. }) && stream.text_of(token) == text)
    }

    /// `toks` printed as rustc's `TokenStream::to_string` spaces them: a space between two
    /// tokens, but none after a joint `Punct`, an opening delimiter, or before a closing one.
    fn print(&self, toks: &[Tok]) -> String {
        let mut out = String::new();
        let mut glue = true;
        for tok in toks {
            let closing = matches!(tok, Tok::Close { .. });
            if !glue && !closing {
                out.push(' ');
            }
            glue = false;
            match *tok {
                Tok::Open { delim, .. } => {
                    out.push_str(match delim {
                        Delim::Paren => "(",
                        Delim::Brace => "{",
                        Delim::Bracket => "[",
                        Delim::Invisible => "",
                    });
                    glue = true;
                }
                Tok::Close { delim } => out.push_str(match delim {
                    Delim::Paren => ")",
                    Delim::Brace => "}",
                    Delim::Bracket => "]",
                    Delim::Invisible => "",
                }),
                Tok::Ident { sym, raw, .. } => {
                    if raw {
                        out.push_str("r#");
                    }
                    out.push_str(self.sym_text(sym));
                }
                Tok::Punct { ch, joint, .. } => {
                    out.push(char::from(ch));
                    glue = joint;
                }
                Tok::Literal { kind, sym, suffix, .. } => {
                    let suffix = suffix.map_or("", |it| self.sym_text(it));
                    write_literal(&mut out, kind, self.sym_text(sym), suffix);
                }
            }
        }
        out
    }

    /// `emit_diagnostic`: the diagnostic and its children, each kept with its first span.
    fn emit(&mut self, r: &mut Reader<'_>, method: Method) -> Result<(), ServerError> {
        let bad = |what| ServerError::Malformed { method: Some(method), what };
        // Diagnostics left to read at each depth: the walk of the tree, without recursion.
        let mut left: Vec<usize, Global> = Vec::new_in(Global);
        left.push(1);
        while let Some(top) = left.last_mut() {
            if *top == 0 {
                left.pop();
                continue;
            }
            *top -= 1;
            let level = level_of(r.u8().map_err(bad)?).map_err(bad)?;
            let message = r.str().map_err(bad)?;
            let spans = r.count().map_err(bad)?;
            let mut first = None;
            for _ in 0..spans {
                let span = r.handle().map_err(bad)?;
                self.span_data(method, span)?;
                first.get_or_insert(span);
            }
            if self.diag_text.len() + message.len() > self.limits.text {
                return Err(ServerError::Limit(ProcLimit::Output));
            }
            let at = self.diag_text.len() as u32;
            self.diag_text.extend_from_slice(message.as_bytes());
            self.diags.push(Diag { level, message: (at, message.len() as u32), span: first });
            let children = r.count().map_err(bad)?;
            left.push(children);
        }
        Ok(())
    }

    /// What the run gave: `Result<TokenStream, PanicMessage>`.
    pub fn outcome(&self, output: &[u8]) -> Result<Outcome, ServerError> {
        let mut r = Reader::new(output);
        let bad = |what| ServerError::Malformed { method: None, what };
        let ok = r.u8().map_err(bad)?;
        let outcome = match ok {
            0 => Outcome::Tokens(if r.some().map_err(bad)? { Some(r.handle().map_err(bad)?) } else { None }),
            1 => {
                // `PanicMessage` is encoded as `Option<&str>`.
                let message = if r.some().map_err(bad)? { r.str().map_err(bad)?.to_owned() } else { "a panic with no message".to_owned() };
                Outcome::Panicked(message)
            }
            other => return Err(bad(Malformed::Tag("the Result tag", other))),
        };
        if !r.is_empty() {
            return Err(bad(Malformed::Short("the output, which has bytes after its end")));
        }
        Ok(outcome)
    }

    /// The stream `handle` (none for a panic) as blaze tokens with their origins, the
    /// diagnostics, and `reads`, in `alloc`.
    pub fn produce<'a>(&mut self, handle: Option<u32>, panicked: Option<&str>, reads: Reads<'a>, alloc: Alloc<'a>) -> Result<Produced<'a>, ProduceError> {
        let mut tokens = TokenStream::new_in(alloc);
        let mut origins: AVec<'a, TokenOrigin> = AVec::new_in(alloc);
        let toks = match handle {
            Some(handle) => self.take(Method::TsDrop, handle).map_err(ProduceError::Server)?,
            None => Vec::new_in(Global),
        };
        let ctx = Ctx::root(self.edition);
        let origin = |spans: &[SpanData], span: SpanId| spans[span as usize - 1].hygiene;
        let mut closes: Vec<SpanId, Global> = Vec::new_in(Global);
        for tok in toks.iter() {
            match *tok {
                Tok::Open { delim, open, close, .. } => {
                    tokens.open(delim, ctx).map_err(ProduceError::Stream)?;
                    origins.push(origin(&self.spans, open));
                    closes.push(close);
                }
                Tok::Close { delim } => {
                    tokens.close(delim, ctx).map_err(ProduceError::Stream)?;
                    let close = closes.pop().unwrap_or(CALL_SITE);
                    origins.push(origin(&self.spans, close));
                }
                Tok::Ident { sym, raw, span } => {
                    let kind = TokenKind::Ident { raw: if raw { Raw::Yes } else { Raw::No }, spacing: Spacing::Alone };
                    tokens.push(kind, self.sym_text(sym), ctx).map_err(ProduceError::Stream)?;
                    origins.push(origin(&self.spans, span));
                }
                Tok::Punct { ch, joint, span } => {
                    let spacing = if joint { Spacing::Joint } else { Spacing::Alone };
                    tokens.punct(char::from(ch), spacing, ctx).map_err(ProduceError::Stream)?;
                    origins.push(origin(&self.spans, span));
                }
                Tok::Literal { kind, sym, suffix, span } => {
                    let mut body = self.sym_text(sym);
                    if matches!(kind, LitKind::Integer | LitKind::Float)
                        && let Some(rest) = body.strip_prefix('-')
                    {
                        tokens.punct('-', Spacing::Alone, ctx).map_err(ProduceError::Stream)?;
                        origins.push(origin(&self.spans, span));
                        body = rest;
                    }
                    let suffix = suffix.map_or("", |it| self.sym_text(it));
                    let mut text = String::with_capacity(body.len() + suffix.len());
                    text.push_str(body);
                    text.push_str(suffix);
                    tokens.literal(kind, &text, suffix.len() as u32, ctx).map_err(ProduceError::Stream)?;
                    origins.push(origin(&self.spans, span));
                }
            }
        }
        let mut text: AVec<'a, u8> = AVec::new_in(alloc);
        let mut diagnostics: AVec<'a, ProcDiagnostic> = AVec::new_in(alloc);
        for diag in self.diags.iter() {
            let (at, len) = diag.message;
            let message = Text { at: text.len() as u32, len };
            text.extend_from_slice(&self.diag_text[at as usize..(at + len) as usize]);
            let at = diag.span.map(|span| origin(&self.spans, span));
            diagnostics.push(ProcDiagnostic::Emitted { level: diag.level, message, at });
        }
        if let Some(panicked) = panicked {
            let message = Text { at: text.len() as u32, len: panicked.len() as u32 };
            text.extend_from_slice(panicked.as_bytes());
            diagnostics.push(ProcDiagnostic::Panicked { message });
        }
        Ok(Produced { tokens, origins, reads, diagnostics, text })
    }
}

#[cfg(test)]
mod tests {
    use blaze_expand::{lex, Edition, LitKind, ProcCall, ProcKind, Reads, TokenKind};
    use blaze_own::Alloc;

    use super::{Server, ServerLimits, SpanId, Tok};

    fn produce_literal(kind: LitKind, text: &str) -> blaze_expand::TokenStream<'static> {
        let alloc = Alloc::global();
        let input = lex("input", Edition::E2021, alloc).expect("the test input lexes");
        let call = ProcCall { kind: ProcKind::FnLike, input: &input, attr_args: None, file: Ok("src/lib.rs"), written: Err(blaze_expand::Unplaced::NoPlace) };
        let mut run_input = Vec::new();
        let mut server = Server::new(Edition::E2021, ServerLimits::STANDARD, &call, None, alloc, &mut run_input).expect("the server starts");
        let sym = server.sym(text).expect("the literal text fits");
        let span = server.spans.len() as SpanId;
        let handle = server.hold(vec![Tok::Literal { kind, sym, suffix: None, span }]).expect("the output stream is held");
        server.produce(Some(handle), None, Reads::new_in(alloc), alloc).expect("the output is produced").tokens
    }

    /// The server of a call of `kind` on `input`, in `file`, written as `written` says, its file
    /// served at `served`.
    fn server_of(
        kind: ProcKind,
        input: &blaze_expand::TokenStream<'_>,
        file: Result<&str, blaze_expand::HostError>,
        written: Result<blaze_expand::WrittenAt<'_>, blaze_expand::Unplaced>,
        served: Option<&str>,
    ) -> Server {
        let empty = blaze_expand::TokenStream::new_in(Alloc::global());
        let attr_args = (kind == ProcKind::Attr).then_some(&empty);
        let call = ProcCall { kind, input, attr_args, file, written };
        let mut run_input = Vec::new();
        Server::new(Edition::E2021, ServerLimits::STANDARD, &call, served, Alloc::global(), &mut run_input).expect("the server starts")
    }

    /// `method` asked of the span `span`: the reply past its `Ok` tag, or why it was refused.
    fn ask(server: &mut Server, method: crate::protocol::Method, span: SpanId) -> Result<Vec<u8>, super::ServerError> {
        let mut request = vec![method as u8];
        crate::wire::Writer { out: &mut request }.handle(span);
        let mut reply = Vec::new();
        server.dispatch(&request, &mut reply)?;
        assert_eq!(reply.first(), Some(&0), "an `Ok` reply");
        Ok(reply[1..].to_vec())
    }

    /// `ask` of a method that answers a string.
    fn ask_str(server: &mut Server, method: crate::protocol::Method, span: SpanId) -> Result<String, super::ServerError> {
        ask(server, method, span).map(|reply| crate::wire::Reader::new(&reply).str().expect("a string").to_owned())
    }

    /// `ask` of a method that answers a `usize`.
    fn ask_number(server: &mut Server, method: crate::protocol::Method, span: SpanId) -> Result<u64, super::ServerError> {
        ask(server, method, span).map(|reply| crate::wire::Reader::new(&reply).usize().expect("a usize"))
    }

    /// `ask` of a method that answers a span: its handle.
    fn ask_span(server: &mut Server, method: crate::protocol::Method, span: SpanId) -> SpanId {
        let reply = ask(server, method, span).expect("a span is answered");
        crate::wire::Reader::new(&reply).handle().expect("a handle")
    }

    /// What `span_file` of the span `pick` chooses answers, for the input `input` of a call in
    /// `file` (not placed): the string, or why it was refused; and whether the server then
    /// records the call's file as a read.
    fn span_file(
        input: &blaze_expand::TokenStream<'_>,
        file: Result<&str, blaze_expand::HostError>,
        method: crate::protocol::Method,
        pick: impl Fn(&Server) -> SpanId,
    ) -> (Result<String, super::ServerError>, bool) {
        let mut server = server_of(ProcKind::FnLike, input, file, Err(blaze_expand::Unplaced::NoPlace), None);
        let span = pick(&server);
        let answered = ask_str(&mut server, method, span);
        (answered, server.asked.file)
    }

    fn span_of(server: &Server, at: usize) -> SpanId {
        match server.input[at] {
            Tok::Ident { span, .. } | Tok::Punct { span, .. } | Tok::Literal { span, .. } => span,
            Tok::Open { open, .. } => open,
            Tok::Close { .. } => panic!("a close has no span of its own"),
        }
    }

    /// turso_macros' `get_caller_file` (macros/src/lib.rs:1690) asks
    /// `first_token.span().start().file()` of its input: 25 of turso's errors (c1647
    /// check.out) were its refusal. A token written in the call's file answers the call's
    /// file as the host shows it, and the run records it as a read. The twin: a host that does
    /// not answer the file refuses it, naming why, and records nothing. The controls: the call
    /// site of a call not placed, a token an expansion made, and a token's `line` stay refused.
    #[test]
    fn span_file_answers_the_calls_file_for_a_token_written_in_it() {
        use crate::protocol::Method;
        use blaze_expand::{Ctx, CtxNode, DefSite, HostAsk, HostError, HostWhy, Mark, MarkOf, Transparency};

        let mut input = lex("x > 0", Edition::E2021, Alloc::global()).expect("the input lexes");
        let site = DefSite { krate: crate::hook::crate_key("m"), module: None };
        let mark = Mark { of: MarkOf::This, transparency: Transparency::SemiOpaque, edition: Edition::E2021, site, local_inner: false };
        let made = input.context(CtxNode { parent: Ctx::root(Edition::E2021), mark }).expect("a context");
        input.ident("y", made).expect("a made token");
        let file = Ok("crates/core/src/lib.rs");

        let first = span_file(&input, file, Method::SpanFile, |s| span_of(s, 0));
        assert_eq!(first, (Ok("crates/core/src/lib.rs".to_owned()), true), "the real case: the call's file, recorded");
        // Any token written in the item answers the same.
        let punct = span_file(&input, file, Method::SpanFile, |s| span_of(s, 1));
        assert_eq!(punct, (Ok("crates/core/src/lib.rs".to_owned()), true));

        let refused = HostError { ask: HostAsk::Place, why: HostWhy::Refused };
        let twin = span_file(&input, Err(refused), Method::SpanFile, |s| span_of(s, 0));
        assert_eq!(twin, (Err(super::ServerError::FileUnknown { why: refused }), false), "no file known: refused, no read");

        let site = span_file(&input, file, Method::SpanFile, |_| super::CALL_SITE);
        let not_placed = super::NotPlaced::Call(blaze_expand::Unplaced::NoPlace);
        assert_eq!(site, (Err(super::ServerError::Unplaced { method: Method::SpanFile, why: not_placed }), false), "a call not placed: its call site's file is refused");
        let made = span_file(&input, file, Method::SpanFile, |s| span_of(s, 3));
        assert_eq!(made, (Err(super::ServerError::FileOfMadeToken), false));
        let line = span_file(&input, file, Method::SpanLine, |s| span_of(s, 0));
        assert_eq!(line, (Err(super::ServerError::Unplaced { method: Method::SpanLine, why: super::NotPlaced::Token }), false), "a token's `line` is not placed");
    }

    /// bevy_scene_macros 0.20.1's `bsn!` asks `Span::call_site().file()`, `.line()` and
    /// `.column()` (src/bsn/mod.rs:32-34): stable since 1.88, refused before, so the crate and
    /// everything above it stopped. A call written at line 3, column 5 of its file answers
    /// them (the column in characters, from 1, as rustc's `CharPos` + 1: the `é` before the
    /// call is one), `mixed_site` the same (its location is the call site's), and each answer
    /// is marked asked, so the run records it as a read and nothing else does. `local_file` is
    /// where the sandbox serves the file. The controls: the same call not placed (an expansion
    /// wrote it) refuses each, naming why; `end()` of the call site, `def_site`, and an
    /// attribute call's line are refused; `start()`/`end()` are empty spans whose
    /// `source_text` is empty.
    #[test]
    fn the_call_sites_line_column_and_file_are_answered_and_marked_asked() {
        use crate::protocol::Method;
        use blaze_expand::{Unplaced, WrittenAt};

        let input = lex("a b", Edition::E2021, Alloc::global()).expect("the input lexes");
        let text = "// one\n// two\n é  bsn! { a b }\n";
        let at = text.find("bsn").expect("the call") as u32;
        let written = Ok(WrittenAt { text, at });
        let file = Ok("crates/scene/src/lib.rs");
        let served = Some("/workspace/crates/scene/src/lib.rs");

        let mut server = server_of(ProcKind::FnLike, &input, file, written, served);
        assert_eq!(server.asked, super::Asked::default(), "nothing asked yet");
        assert_eq!(ask_number(&mut server, Method::SpanLine, super::CALL_SITE), Ok(3));
        assert_eq!(server.asked, super::Asked { line: true, ..super::Asked::default() }, "only the line is asked");
        assert_eq!(ask_number(&mut server, Method::SpanColumn, super::CALL_SITE), Ok(5), "` é  ` is four characters: column 5");
        assert_eq!(ask_number(&mut server, Method::SpanLine, super::MIXED_SITE), Ok(3), "mixed_site is located at the call site");
        assert_eq!(ask_str(&mut server, Method::SpanFile, super::CALL_SITE).as_deref(), Ok("crates/scene/src/lib.rs"));
        let local = ask(&mut server, Method::SpanLocalFile, super::CALL_SITE).expect("local_file is answered");
        let mut r = crate::wire::Reader::new(&local);
        assert_eq!((r.some(), r.str()), (Ok(true), Ok("/workspace/crates/scene/src/lib.rs")), "where the sandbox serves the file");
        assert_eq!(server.asked, super::Asked { file: true, line: true, column: true, local_file: true, site: true });

        // `start()` is placed where the span starts; `end()` is not placed.
        let start = ask_span(&mut server, Method::SpanStart, super::CALL_SITE);
        assert_eq!(ask_number(&mut server, Method::SpanLine, start), Ok(3));
        let end = ask_span(&mut server, Method::SpanEnd, super::CALL_SITE);
        let site_end = super::ServerError::Unplaced { method: Method::SpanLine, why: super::NotPlaced::SiteEnd };
        assert_eq!(ask_number(&mut server, Method::SpanLine, end), Err(site_end));
        let def = super::ServerError::Unplaced { method: Method::SpanLine, why: super::NotPlaced::DefSite };
        assert_eq!(ask_number(&mut server, Method::SpanLine, super::DEF_SITE), Err(def));
        let token = span_of(&server, 0);
        let token_start = ask_span(&mut server, Method::SpanStart, token);
        let empty = ask(&mut server, Method::SpanSourceText, token_start).expect("source_text is answered");
        let mut r = crate::wire::Reader::new(&empty);
        assert_eq!((r.some(), r.str()), (Ok(true), Ok("")), "the empty span before a token covers no text");
        let whole = ask(&mut server, Method::SpanSourceText, token).expect("source_text is answered");
        let mut r = crate::wire::Reader::new(&whole);
        assert_eq!((r.some(), r.str()), (Ok(true), Ok("a")), "twin: the token itself");

        // The twin: the call an expansion wrote (or a body copied from one) is not placed.
        let mut elsewhere = server_of(ProcKind::FnLike, &input, file, Err(Unplaced::Elsewhere), served);
        let not_placed = |method| super::ServerError::Unplaced { method, why: super::NotPlaced::Call(Unplaced::Elsewhere) };
        assert_eq!(ask_number(&mut elsewhere, Method::SpanLine, super::CALL_SITE), Err(not_placed(Method::SpanLine)));
        assert_eq!(ask_number(&mut elsewhere, Method::SpanColumn, super::CALL_SITE), Err(not_placed(Method::SpanColumn)));
        assert_eq!(ask_str(&mut elsewhere, Method::SpanFile, super::CALL_SITE), Err(not_placed(Method::SpanFile)));
        assert_eq!(elsewhere.asked, super::Asked::default(), "a refusal asks nothing");

        // An attribute call written in its file: its call site's file is that file, its line is
        // the attribute's, which is not placed.
        let mut attr = server_of(ProcKind::Attr, &input, file, Err(Unplaced::AttrOrDerive), served);
        assert_eq!(ask_str(&mut attr, Method::SpanFile, super::CALL_SITE).as_deref(), Ok("crates/scene/src/lib.rs"));
        let attr_line = super::ServerError::Unplaced { method: Method::SpanLine, why: super::NotPlaced::Call(Unplaced::AttrOrDerive) };
        assert_eq!(ask_number(&mut attr, Method::SpanLine, super::CALL_SITE), Err(attr_line));
    }

    #[test]
    fn a_literal_payload_keeps_a_leading_minus_inside_strings_but_splits_numeric_minus() {
        let string = produce_literal(LitKind::Str, "-output");
        assert!(matches!(string.tokens()[0].kind, TokenKind::Literal { kind: LitKind::Str, suffix_len: 0, .. }));
        assert_eq!(string.text_at(0), "-output");

        let integer = produce_literal(LitKind::Integer, "-1");
        assert_eq!(integer.tokens().len(), 2);
        assert!(matches!(integer.tokens()[0].kind, TokenKind::Punct { char: '-', .. }));
        assert!(matches!(integer.tokens()[1].kind, TokenKind::Literal { kind: LitKind::Integer, .. }));
        assert_eq!(integer.text_at(1), "1");
    }
}

/// Why the output could not be made blaze tokens.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProduceError {
    Server(ServerError),
    Stream(blaze_expand::StreamError),
}

/// The index of the `Close` matching the `Open` at `open`.
fn close_index(toks: &[Tok], open: usize) -> usize {
    let mut depth = 0usize;
    for (i, tok) in toks.iter().enumerate().skip(open) {
        match tok {
            Tok::Open { .. } => depth += 1,
            Tok::Close { .. } => {
                depth -= 1;
                if depth == 0 {
                    return i;
                }
            }
            _ => {}
        }
    }
    toks.len().saturating_sub(1)
}
