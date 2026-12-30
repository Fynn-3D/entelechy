//! Recursive-descent parser producing the AST in the crate root.

use crate::lexer::{Lexeme, Token, tokenize};
use crate::{
    Annotation, AnnotationArg, AnnotationValue, AssignStep, AssignTarget, BinaryOp, BindingDecl,
    Block, CarryDecl, Document, Expr, ExprKind, FnDecl, FramesDecl, GroupDecl, Kernel, MatchArm,
    MergeDecl, NodeBlock, NodeDecl, NodeKind, NodeMember, NodeMemberAt, Outline, PackageDecl,
    ParamDecl, ParseError, PortDecl, PrefixDecl, PresentDecl, RequireDecl, ScatterDecl, SourceRef,
    Span, Spanned, Statement, StatementKind, StructDecl, TypeAlias, Use, WriteDecl,
};

/// Parses a document: `use`, `kernel`, `input`, `output`, and `node` items.
pub fn parse_document(source: &str) -> Result<Document, ParseError> {
    crate::on_a_deep_stack(|| read_document(source)).map(|(document, _)| document)
}

/// Where each statement of a document was written; fails where
/// [`parse_document`] fails.
pub fn outline(source: &str) -> Result<Outline, ParseError> {
    crate::on_a_deep_stack(|| read_document(source)).map(|(_, outline)| outline)
}

fn read_document(source: &str) -> Result<(Document, Outline), ParseError> {
    let tokens = tokenize(source)?;
    let mut parser = Parser {
        source,
        tokens,
        position: 0,
        pending_gt: 0,
        temporaries: 0,
        depth: 0,
        read_ifs: std::collections::HashMap::new(),
        block: None,
    };
    let mut outline = Outline::default();
    let mut document = Document {
        package: None,
        uses: Vec::new(),
        structs: Vec::new(),
        types: Vec::new(),
        functions: Vec::new(),
        kernels: Vec::new(),
        inputs: Vec::new(),
        params: Vec::new(),
        requires: Vec::new(),
        outputs: Vec::new(),
        writes: Vec::new(),
        presents: Vec::new(),
        nodes: Vec::new(),
    };
    loop {
        let start = parser.start();
        let annotations = parser.annotations()?;
        if !annotations.is_empty()
            && !matches!(
                parser.peek(),
                Token::Ident(w) if matches!(w.as_str(), "kernel" | "param" | "input")
            )
        {
            return Err(ParseError {
                span: annotations[0].name.span,
                message:
                    "annotations (`@...`) apply to `kernel`, `param`, `input`, `output`, or `memory` declarations"
                        .into(),
            });
        }
        let kind = match parser.peek().clone() {
            Token::Eof => break,
            Token::Ident(word) if word == "use" => {
                parser.next();
                let (token, span) = parser.next();
                let Token::Str(path) = token else {
                    return Err(ParseError {
                        span,
                        message: format!("`use` needs a quoted path, found {}", token.describe()),
                    });
                };
                parser.expect_punct(";")?;
                document.uses.push(Use {
                    path: Spanned { value: path, span },
                });
                StatementKind::Use
            }
            Token::Ident(word) if word == "package" => {
                let span = parser.next().1;
                if document.package.is_some() {
                    return Err(ParseError {
                        span,
                        message: "a document declares one package".into(),
                    });
                }
                document.package = Some(parser.package()?);
                StatementKind::Package
            }
            Token::Ident(word) if word == "kernel" => {
                document
                    .kernels
                    .push(parser.kernel(false, annotations, start)?);
                StatementKind::Kernel
            }
            Token::Ident(word) if word == "struct" => {
                parser.next();
                document.structs.push(parser.struct_decl()?);
                StatementKind::Struct
            }
            Token::Ident(word) if word == "type" => {
                parser.next();
                document.types.push(parser.type_alias()?);
                StatementKind::Type
            }
            Token::Ident(word) if word == "fn" => {
                parser.next();
                document.functions.push(parser.function()?);
                StatementKind::Fn
            }
            Token::Ident(word) if word == "input" => {
                parser.next();
                document.inputs.push(parser.port(false, annotations)?);
                StatementKind::Input
            }
            Token::Ident(word) if word == "param" => {
                parser.next();
                document.params.push(parser.param(annotations)?);
                StatementKind::Param
            }
            Token::Ident(word) if word == "require" => {
                parser.next();
                let name = parser.ident("a requirement's name")?;
                parser.expect_punct(":")?;
                let condition = parser.expr()?;
                parser.expect_punct(";")?;
                document.requires.push(RequireDecl { name, condition });
                StatementKind::Require
            }
            Token::Ident(word) if word == "output" => {
                parser.next();
                let name = parser.ident("an output name")?;
                parser.expect_punct("<-")?;
                let source = parser.source_ref()?;
                if parser.is_keyword("to") {
                    parser.next();
                    parser.destination(&name.value, &mut document)?;
                }
                parser.expect_punct(";")?;
                document.outputs.push((name, source));
                StatementKind::Output
            }
            Token::Ident(word) if word == "node" => {
                parser.next();
                document.nodes.push(parser.node()?);
                StatementKind::Node
            }
            Token::Ident(word) if word == "const" => {
                return Err(parser.error(
                    "Entelechy has no `const` declaration; define a zero-argument `fn name() -> Type { return value; }` or a `param name: Type = value;`",
                ));
            }
            Token::Ident(word)
                if matches!(
                    word.as_str(),
                    "void" | "float" | "int" | "bool" | "vec2" | "vec3" | "vec4"
                ) =>
            {
                return Err(parser.error(
                    "declare functions with `fn name(arg: Type) -> ReturnType { ... }` (types are capitalized: `Float`, `Int`, `Bool`, `Vec2`, `Vec3`, `Vec4`)",
                ));
            }
            _ => {
                return Err(parser.unexpected(
                    "`use`, `struct`, `type`, `fn`, `kernel`, `input`, `param`, `require`, `output`, or `node`",
                ));
            }
        };
        let name = match kind {
            StatementKind::Use => document.uses.last().map(|u| u.path.value.clone()),
            StatementKind::Package => Some(String::new()),
            StatementKind::Struct => document.structs.last().map(|d| d.name.value.clone()),
            StatementKind::Type => document.types.last().map(|d| d.name.value.clone()),
            StatementKind::Fn => document.functions.last().map(|d| d.name.value.clone()),
            StatementKind::Kernel => document
                .kernels
                .last()
                .and_then(|k| k.id.as_ref())
                .map(|id| id.value.clone()),
            StatementKind::Input => document.inputs.last().map(|d| d.name.value.clone()),
            StatementKind::Param => document.params.last().map(|d| d.name.value.clone()),
            StatementKind::Require => document.requires.last().map(|d| d.name.value.clone()),
            StatementKind::Output => document.outputs.last().map(|(name, _)| name.value.clone()),
            StatementKind::Node => document.nodes.last().map(|d| d.name.value.clone()),
        };
        // Only a node statement has a block.
        let block = parser.block.take().filter(|_| kind == StatementKind::Node);
        outline.statements.push(Statement {
            kind,
            name: name.unwrap_or_default(),
            range: start..parser.previous_end(),
            block,
        });
    }
    crate::scope::document_scope(&mut document);
    Ok((document, outline))
}

/// Parses one literal expression, as written in a document value position.
pub fn parse_literal(source: &str) -> Result<Expr, ParseError> {
    crate::on_a_deep_stack(|| read_literal(source))
}

fn read_literal(source: &str) -> Result<Expr, ParseError> {
    let tokens = tokenize(source)?;
    let mut parser = Parser {
        source,
        tokens,
        position: 0,
        pending_gt: 0,
        temporaries: 0,
        depth: 0,
        read_ifs: std::collections::HashMap::new(),
        block: None,
    };
    let expr = parser.expr()?;
    if parser.peek() != &Token::Eof {
        return Err(parser.unexpected("end of the value"));
    }
    Ok(expr)
}

/// Parses exactly one Kernel from source text.
pub fn parse(source: &str) -> Result<Kernel, ParseError> {
    let document = parse_document(source)?;
    let mut kernels = document.kernels;
    if !document.nodes.is_empty()
        || !document.uses.is_empty()
        || !document.inputs.is_empty()
        || !document.params.is_empty()
        || !document.outputs.is_empty()
        || !document.structs.is_empty()
        || !document.types.is_empty()
    {
        return Err(ParseError {
            span: Span { line: 1, column: 1 },
            message: "expected a single kernel, found graph items".into(),
        });
    }
    match kernels.len() {
        1 => Ok(kernels.remove(0)),
        count => Err(ParseError {
            span: Span { line: 1, column: 1 },
            message: format!("expected a single kernel, found {count}"),
        }),
    }
}

/// How a block parsed as an arm of a statement-level `if` ends.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ArmKind {
    /// Statements alone; every path falls through to what follows the `if`.
    Fall,
    /// Exits early on some paths and falls through on others.
    Partial,
    /// Every path exits via `return` or `break` (or an exhaustive `if` of them).
    Exit,
    /// Ends in a bare tail value expression (not `return` or `break`).
    Value,
}

struct Parser<'a> {
    source: &'a str,
    tokens: Vec<Lexeme>,
    position: usize,
    /// Unconsumed `>` characters remaining from splitting `>>` or `>>>` while
    /// closing nested generic type argument lists.
    pending_gt: u8,
    /// Count of hidden names `let { ... }` has made.
    temporaries: usize,
    /// Current nesting depth, at most [`MAX_NESTING`](crate::MAX_NESTING).
    depth: usize,
    /// By token position: an `if` whose first arm was read before its
    /// `else` made it an expression (condition, arm, `else` position).
    /// Reusing it keeps nested `if`s linear.
    read_ifs: std::collections::HashMap<usize, (Expr, Block, usize)>,
    /// The last node block read, for the outline.
    block: Option<NodeBlock>,
}

impl Parser<'_> {
    /// How many values one `match` range may hold: a byte's worth.
    const RANGE_LIMIT: i64 = 256;

    /// Runs one level of reading and restores the depth however it ends.
    fn nested<T>(
        &mut self,
        level: impl FnOnce(&mut Self) -> Result<T, ParseError>,
    ) -> Result<T, ParseError> {
        let depth = self.depth;
        let read = level(self);
        self.depth = depth;
        read
    }

    /// One level deeper; past [`MAX_NESTING`](crate::MAX_NESTING) an
    /// error, which bounds the stack of every later recursive pass.
    fn deeper(&mut self) -> Result<(), ParseError> {
        self.depth += 1;
        if self.depth > crate::MAX_NESTING {
            return Err(self.error(format!(
                "this nests or chains more than {} deep; bind parts of it with `let`",
                crate::MAX_NESTING
            )));
        }
        Ok(())
    }

    /// A binary operation, one more link in its chain.
    fn binary(&mut self, op: BinaryOp, left: Expr, right: Expr) -> Result<Expr, ParseError> {
        self.deeper()?;
        Ok(binary(op, left, right))
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.position].token
    }

    fn span(&self) -> Span {
        self.tokens[self.position].span
    }

    /// Byte offset where the current token starts.
    fn start(&self) -> usize {
        self.tokens[self.position].start
    }

    /// Byte offset where the previous token ended.
    fn previous_end(&self) -> usize {
        self.tokens[self.position.saturating_sub(1)].end
    }

    fn next(&mut self) -> (Token, Span) {
        let lexeme = &self.tokens[self.position];
        let token = (lexeme.token.clone(), lexeme.span);
        if self.position + 1 < self.tokens.len() {
            self.position += 1;
        }
        token
    }

    fn error(&self, message: impl Into<String>) -> ParseError {
        ParseError {
            span: self.span(),
            message: message.into(),
        }
    }

    fn unexpected(&self, expected: &str) -> ParseError {
        self.error(format!(
            "expected {expected}, found {}",
            self.peek().describe()
        ))
    }

    fn is_punct(&self, punct: &str) -> bool {
        matches!(self.peek(), Token::Punct(p) if *p == punct)
    }

    /// Where output `output` goes after its `to`: a bare name is a Host
    /// device (the language knows none; the Host's table does); a quoted
    /// path is a file, `bytes` or `files` before it how the Field is
    /// written there.
    fn destination(&mut self, output: &str, document: &mut Document) -> Result<(), ParseError> {
        let device = match self.peek() {
            Token::Ident(word) if word != "bytes" && word != "files" => Some(word.clone()),
            _ => None,
        };
        if let Some(device) = device {
            let (_, span) = self.next();
            document.presents.push(PresentDecl {
                output: output.to_owned(),
                device: Spanned {
                    value: device,
                    span,
                },
            });
            return Ok(());
        }
        let bytes = self.is_keyword("bytes");
        let files = self.is_keyword("files");
        if bytes || files {
            self.next();
        }
        let (token, span) = self.next();
        let Token::Str(path) = token else {
            return Err(ParseError {
                span,
                message: format!(
                    "an output goes `to` a quoted path, `to bytes` and a quoted path, `to files` and a quoted directory, or a Host device by its name (`to clipboard`, `to sound`), found {}",
                    token.describe()
                ),
            });
        };
        document.writes.push(WriteDecl {
            output: output.to_owned(),
            path: Spanned { value: path, span },
            bytes,
            files,
        });
        Ok(())
    }

    fn is_keyword(&self, keyword: &str) -> bool {
        matches!(self.peek(), Token::Ident(name) if name == keyword)
    }

    fn eat_punct(&mut self, punct: &str) -> bool {
        if self.is_punct(punct) {
            self.next();
            true
        } else {
            false
        }
    }

    fn expect_punct(&mut self, punct: &str) -> Result<Span, ParseError> {
        if self.is_punct(punct) {
            Ok(self.next().1)
        } else {
            Err(self.unexpected(&format!("`{punct}`")))
        }
    }

    /// A name declared or bound here: a plain word, never qualified.
    fn ident(&mut self, what: &str) -> Result<Spanned<String>, ParseError> {
        if let Token::Ident(name) = self.peek()
            && let Some((package, plain)) = name.split_once("::")
        {
            let message = format!(
                "expected {what}; `{name}` names what the package `{package}` declares, and a name declared or bound here is a plain word, `{plain}`"
            );
            return Err(ParseError {
                span: self.span(),
                message,
            });
        }
        self.name(what)
    }

    /// A name used here, plain or qualified by a package (`random::Ray`).
    fn name(&mut self, what: &str) -> Result<Spanned<String>, ParseError> {
        match self.peek() {
            Token::Ident(name) if !RESERVED.contains(&name.as_str()) => {
                let (Token::Ident(value), span) = self.next() else {
                    unreachable!()
                };
                Ok(Spanned { value, span })
            }
            // A word the language keeps for itself says so.
            Token::Ident(word) => {
                let word = word.clone();
                Err(ParseError {
                    span: self.span(),
                    message: format!(
                        "expected {what}; `{word}` is a word the language keeps for itself, so name it otherwise"
                    ),
                })
            }
            _ => Err(self.unexpected(what)),
        }
    }

    fn keyword(&mut self, keyword: &str) -> Result<Span, ParseError> {
        if self.is_keyword(keyword) {
            Ok(self.next().1)
        } else {
            Err(self.unexpected(&format!("`{keyword}`")))
        }
    }

    /// Any identifier token, reserved words included; dotted names such as
    /// `input.read` are made of these.
    fn raw_ident(&mut self, what: &str) -> Result<Spanned<String>, ParseError> {
        match self.peek() {
            Token::Ident(_) => {
                let (Token::Ident(value), span) = self.next() else {
                    unreachable!()
                };
                Ok(Spanned { value, span })
            }
            _ => Err(self.unexpected(what)),
        }
    }

    fn dotted_name(&mut self, what: &str) -> Result<Spanned<String>, ParseError> {
        let first = self.raw_ident(what)?;
        let mut value = first.value;
        while self.eat_punct(".") {
            value.push('.');
            value.push_str(&self.raw_ident("a name segment")?.value);
        }
        Ok(Spanned {
            value,
            span: first.span,
        })
    }

    /// Parses zero or more leading `@name` / `@name(arg, key = value, ...)` annotations.
    fn annotations(&mut self) -> Result<Vec<Annotation>, ParseError> {
        let mut out = Vec::new();
        while self.is_punct("@") {
            let start = self.start();
            self.next();
            let name = self.raw_ident("an annotation name after `@`")?;
            let mut args = Vec::new();
            if self.eat_punct("(") {
                while !self.is_punct(")") {
                    let is_named = matches!(self.peek(), Token::Ident(_))
                        && matches!(
                            self.tokens.get(self.position + 1).map(|l| &l.token),
                            Some(Token::Punct("="))
                        );
                    let key = if is_named {
                        let k = self.raw_ident("an annotation argument name")?;
                        self.expect_punct("=")?;
                        Some(k)
                    } else {
                        None
                    };
                    let value = self.annotation_value()?;
                    args.push(AnnotationArg { key, value });
                    if !self.eat_punct(",") {
                        break;
                    }
                }
                self.expect_punct(")")?;
            }
            let end = self.previous_end();
            out.push(Annotation {
                name,
                args,
                range: start..end,
            });
        }
        Ok(out)
    }

    fn annotation_value(&mut self) -> Result<AnnotationValue, ParseError> {
        let neg = self.eat_punct("-");
        let (token, span) = self.next();
        if neg {
            return match token {
                Token::Int(v) | Token::Long(v) => Ok(AnnotationValue::Int(v.wrapping_neg())),
                Token::Float(v) | Token::Double(v) => Ok(AnnotationValue::Float(-v)),
                other => Err(ParseError {
                    span,
                    message: format!(
                        "expected a number after `-` in annotation, found {}",
                        other.describe()
                    ),
                }),
            };
        }
        match token {
            Token::Str(s) => Ok(AnnotationValue::Str(s)),
            Token::Int(v) | Token::Long(v) => Ok(AnnotationValue::Int(v)),
            Token::Float(v) | Token::Double(v) => Ok(AnnotationValue::Float(v)),
            Token::Ident(w) if w == "true" => Ok(AnnotationValue::Bool(true)),
            Token::Ident(w) if w == "false" => Ok(AnnotationValue::Bool(false)),
            Token::Ident(w) => Ok(AnnotationValue::Ident(w)),
            other => Err(ParseError {
                span,
                message: format!(
                    "expected a string, number, bool, or identifier in annotation, found {}",
                    other.describe()
                ),
            }),
        }
    }

    /// Parses `kernel [id@version] { ... }`. Inline Kernels (inside a node)
    /// may omit the id, wire their inputs, and set `domain`.
    fn kernel(
        &mut self,
        inline: bool,
        annotations: Vec<Annotation>,
        decl_start: usize,
    ) -> Result<Kernel, ParseError> {
        let start = decl_start;
        self.keyword("kernel")?;
        let id = if self.is_punct("{") {
            if !inline {
                return Err(self.error(
                    "a kernel outside a node needs an id, for example `kernel image.blur@1`",
                ));
            }
            None
        } else {
            let mut id = self.dotted_name("a kernel name")?;
            if self.eat_punct("@") {
                match self.next() {
                    (Token::Int(version), _) => id.value = format!("{}@{version}", id.value),
                    (token, span) => {
                        return Err(ParseError {
                            span,
                            message: format!(
                                "expected a version number, found {}",
                                token.describe()
                            ),
                        });
                    }
                }
            } else {
                return Err(self.error("a kernel id needs a version, for example `image.blur@1`"));
            }
            Some(id)
        };
        let mut domain = None;
        let mut domain_range = None;
        self.expect_punct("{")?;
        let mut requires = None;
        let mut contract_requires: Vec<(Spanned<String>, Expr)> = Vec::new();
        let mut contract_ensures: Vec<(Spanned<String>, Expr)> = Vec::new();
        let mut budget: Option<Spanned<u32>> = None;
        let mut inputs = Vec::new();
        let mut params = Vec::new();
        let mut outputs = Vec::new();
        let mut memories = Vec::new();
        let mut structs = Vec::new();
        let mut types = Vec::new();
        let mut functions = Vec::new();
        let mut compute = None;
        let mut merge = None;
        let mut carry = None;
        let mut scatter = None;
        let mut prefix = None;
        let mut group = None;
        let mut over = None;
        while !self.is_punct("}") {
            let item_anns = self.annotations()?;
            let span = self.span();
            let Token::Ident(keyword) = self.peek().clone() else {
                return Err(self.unexpected("a kernel item"));
            };
            if !item_anns.is_empty()
                && !matches!(keyword.as_str(), "input" | "output" | "memory" | "param")
            {
                return Err(ParseError {
                    span: item_anns[0].name.span,
                    message:
                        "annotations inside a kernel apply to `param`, `input`, `output`, or `memory` declarations"
                            .into(),
                });
            }
            match keyword.as_str() {
                "requires" => {
                    if requires.is_some() {
                        return Err(self.error("`requires` is declared twice"));
                    }
                    self.next();
                    requires = Some(self.requires()?);
                }
                "require" => {
                    self.next();
                    let expr_span = self.span();
                    let expr_start = self.start();
                    let expr = self.expr()?;
                    let expr_end = self.previous_end();
                    let text = self.source[expr_start..expr_end].trim().to_owned();
                    self.expect_punct(";")?;
                    contract_requires.push((
                        Spanned {
                            value: text,
                            span: expr_span,
                        },
                        expr,
                    ));
                }
                "ensure" => {
                    self.next();
                    let expr_span = self.span();
                    let expr_start = self.start();
                    let expr = self.expr()?;
                    let expr_end = self.previous_end();
                    let text = self.source[expr_start..expr_end].trim().to_owned();
                    self.expect_punct(";")?;
                    contract_ensures.push((
                        Spanned {
                            value: text,
                            span: expr_span,
                        },
                        expr,
                    ));
                }
                "budget" => {
                    self.next();
                    let (token, span) = self.next();
                    let value = match token {
                        Token::Int(value) | Token::Long(value) => u32::try_from(value).ok(),
                        _ => None,
                    }
                    .ok_or_else(|| ParseError {
                        span,
                        message:
                            "`budget` takes the loop iterations an element may run, a whole number"
                                .to_owned(),
                    })?;
                    self.expect_punct(";")?;
                    if budget.replace(Spanned { value, span }).is_some() {
                        return Err(ParseError {
                            span,
                            message: "`budget` is declared twice".to_owned(),
                        });
                    }
                }
                "input" => {
                    self.next();
                    inputs.push(self.port(inline, item_anns)?);
                }
                "output" => {
                    self.next();
                    outputs.push(self.port(false, item_anns)?);
                }
                "memory" => {
                    self.next();
                    memories.push(self.port(false, item_anns)?);
                }
                "domain" if inline => {
                    let statement_start = self.start();
                    self.next();
                    self.expect_punct("=")?;
                    let value = self.expr()?;
                    self.expect_punct(";")?;
                    domain_range = Some(statement_start..self.previous_end());
                    if domain.replace(value).is_some() {
                        return Err(self.error("`domain` is set twice"));
                    }
                }
                "param" => {
                    self.next();
                    let param = self.param(item_anns)?;
                    // A node sets these itself; a parameter so named could
                    // not be set.
                    if matches!(param.name.value.as_str(), "domain" | "async" | "awake") {
                        return Err(ParseError {
                            span: param.name.span,
                            message: format!(
                                "a node sets `{}` itself, so no parameter is named it",
                                param.name.value
                            ),
                        });
                    }
                    params.push(param);
                }
                "fn" => {
                    self.next();
                    functions.push(self.function()?);
                }
                "struct" => {
                    self.next();
                    structs.push(self.struct_decl()?);
                }
                "type" => {
                    self.next();
                    types.push(self.type_alias()?);
                }
                "compute" => {
                    if compute.is_some() {
                        return Err(self.error(
                            if carry.is_some() || scatter.is_some() || prefix.is_some() {
                                "a kernel has one of `compute`, `scan`, `scatter`, `prefix`, or `group`"
                            } else {
                                "`compute` is declared twice"
                            },
                        ));
                    }
                    self.next();
                    over = self.over()?;
                    compute = Some(self.block()?);
                }
                "scatter" => {
                    if compute.is_some() {
                        return Err(self.error(
                            "a kernel has one of `compute`, `scan`, `scatter`, `prefix`, or `group`",
                        ));
                    }
                    self.next();
                    over = self.over()?;
                    self.keyword("into")?;
                    let into = self.ident("an input name")?;
                    self.keyword("with")?;
                    let combine = self.ident("`sum`, `min`, `max`, or `last`")?;
                    compute = Some(self.block()?);
                    scatter = Some(ScatterDecl {
                        into,
                        combine,
                        span,
                    });
                }
                "prefix" => {
                    if compute.is_some() {
                        return Err(self.error(
                            "a kernel has one of `compute`, `scan`, `scatter`, `prefix`, or `group`",
                        ));
                    }
                    self.next();
                    over = self.over()?;
                    self.keyword("with")?;
                    let combine = self.ident("`sum`, `min`, or `max`")?;
                    compute = Some(self.block()?);
                    prefix = Some(PrefixDecl { combine, span });
                }
                "group" => {
                    if compute.is_some() {
                        return Err(self.error(
                            "a kernel has one of `compute`, `scan`, `scatter`, `prefix`, or `group`",
                        ));
                    }
                    self.next();
                    let size = self.group_size()?;
                    compute = Some(self.block()?);
                    group = Some(GroupDecl { size, span });
                }
                "scan" => {
                    if compute.is_some() {
                        return Err(self.error(
                            "a kernel has one of `compute`, `scan`, `scatter`, `prefix`, or `group`",
                        ));
                    }
                    self.next();
                    over = self.over()?;
                    self.keyword("with")?;
                    let name = self.ident("a carried value name")?;
                    self.expect_punct("=")?;
                    let init = self.expr()?;
                    compute = Some(self.block()?);
                    carry = Some(CarryDecl { name, init, span });
                }
                "merge" => {
                    if merge.is_some() {
                        return Err(self.error("`merge` is declared twice"));
                    }
                    self.next();
                    self.expect_punct("(")?;
                    let a = self.ident("a value name")?;
                    self.expect_punct(",")?;
                    let b = self.ident("a value name")?;
                    self.expect_punct(")")?;
                    let body = self.block()?;
                    merge = Some(MergeDecl { a, b, body, span });
                }
                _ => {
                    let items = KERNEL_ITEMS
                        .iter()
                        .filter(|item| inline || **item != "domain")
                        .map(|item| format!("`{item}`"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    // A port wired as a node's member, inside a Kernel
                    // written in place, where its input carries it.
                    let wired = inline
                        && matches!(
                            self.tokens.get(self.position + 1).map(|t| &t.token),
                            Some(Token::Punct(p)) if *p == "<-" || *p == "<~"
                        );
                    // A node's own member, which a node placing a named
                    // Kernel takes and one written in place cannot.
                    let placing =
                        inline && matches!(keyword.as_str(), "times" | "carry" | "async" | "awake");
                    let hint = if wired {
                        format!(
                            "; a Kernel written in place wires an input where it declares it: `input {keyword}: T <- node.port;` or `input {keyword}: T <~ node.port from initial;`"
                        )
                    } else if placing {
                        format!(
                            "; `{keyword}` belongs to a node placing a named Kernel: declare it in the document, `kernel name.step@1 {{ ... }}`, and place it, `node n: name.step@1 {{ times = 12; carry port <- result; }}`"
                        )
                    } else {
                        String::new()
                    };
                    return Err(ParseError {
                        span,
                        message: format!("expected one of {items}, found `{keyword}`{hint}"),
                    });
                }
            }
        }
        let compute = compute.ok_or_else(|| {
            self.error("kernel has no `compute`, `scan`, `scatter`, `prefix`, or `group` block")
        })?;
        self.expect_punct("}")?;
        let end = self.previous_end();
        Ok(Kernel {
            range: start..end,
            annotations,
            id,
            domain,
            domain_range,
            requires: requires.unwrap_or_default(),
            budget,
            inputs,
            params,
            outputs,
            memories,
            structs,
            types,
            functions,
            over,
            compute,
            merge,
            carry,
            scatter,
            prefix,
            group,
            contract_requires,
            contract_ensures,
        })
    }

    /// `over name` after a mode's word: the input it walks; `None` where
    /// the word is not there.
    fn over(&mut self) -> Result<Option<Spanned<String>>, ParseError> {
        if !self.is_keyword("over") {
            return Ok(None);
        }
        self.next();
        Ok(Some(self.ident("the input it walks")?))
    }

    /// A group's lane count after `group`: a whole number from 1 to 256.
    fn group_size(&mut self) -> Result<Spanned<u32>, ParseError> {
        let (token, span) = self.next();
        let size = match token {
            Token::Int(n) => n,
            _ => {
                return Err(ParseError {
                    span,
                    message: "`group` takes how many elements a group holds, a whole number from 1 to 256: `group 64 { ... }`".into(),
                });
            }
        };
        if !(1..=256).contains(&size) {
            return Err(ParseError {
                span,
                message: format!(
                    "a group holds 1 to 256 elements, as every device runs them together; `{size}` is not"
                ),
            });
        }
        Ok(Spanned {
            value: size as u32,
            span,
        })
    }

    /// Whether a generic type argument list closes next (`>`, `>>`, `>>>`, or pending).
    fn is_type_close(&self) -> bool {
        self.pending_gt > 0
            || self.is_punct(">")
            || self.is_punct(">>")
            || self.is_punct(">>>")
    }

    /// Consumes one closing `>` of a generic type list, splitting `>>` or `>>>`
    /// into pending `>` characters without mutating the token stream.
    fn expect_type_close(&mut self) -> Result<Span, ParseError> {
        if self.pending_gt > 0 {
            self.pending_gt -= 1;
            return Ok(self.span());
        }
        match self.peek() {
            Token::Punct(">") => Ok(self.next().1),
            Token::Punct(">>") => {
                let (_, span) = self.next();
                self.pending_gt += 1;
                Ok(span)
            }
            Token::Punct(">>>") => {
                let (_, span) = self.next();
                self.pending_gt += 2;
                Ok(span)
            }
            _ => Err(self.unexpected("`>`")),
        }
    }

    /// Parses optional `<T, U, const N>` generic parameters on `struct`, `type`, or `fn`.
    fn generic_params(&mut self) -> Result<Vec<Spanned<String>>, ParseError> {
        let mut generics = Vec::new();
        if !self.eat_punct("<") {
            return Ok(generics);
        }
        while !self.is_type_close() {
            if self.is_keyword("const") {
                let cspan = self.next().1;
                let param = self.ident("a const parameter name")?;
                // Accept optional `: Int` annotation after `const N`.
                if self.eat_punct(":") {
                    let ty = self.ident("`Int`")?;
                    if ty.value != "Int" {
                        return Err(ParseError {
                            span: ty.span,
                            message: format!(
                                "const generic parameters have type `Int`, not `{}`",
                                ty.value
                            ),
                        });
                    }
                }
                generics.push(Spanned {
                    value: format!("const {}", param.value),
                    span: cspan,
                });
            } else {
                generics.push(self.ident("a type parameter")?);
            }
            if !self.eat_punct(",") {
                break;
            }
        }
        self.expect_type_close()?;
        if generics.is_empty() {
            return Err(self.error("a `<>` names at least one type parameter (or `const N`)"));
        }
        Ok(generics)
    }

    /// Parses `<Arg0, Arg1, ...>` after `<` has been consumed; each argument
    /// is either a positive integer literal (for `const N`) or a type name.
    fn generic_type_args(&mut self) -> Result<Vec<String>, ParseError> {
        let mut args = Vec::new();
        while !self.is_type_close() {
            if let &Token::Int(n) = self.peek() {
                let (_, span) = self.next();
                if n <= 0 {
                    return Err(ParseError {
                        span,
                        message: format!(
                            "a const generic argument must be a positive integer, found {n}"
                        ),
                    });
                }
                args.push(n.to_string());
            } else {
                let ty = self.nested(|p| {
                    p.deeper()?;
                    p.type_name()
                })?;
                args.push(ty.value);
            }
            if !self.eat_punct(",") {
                break;
            }
        }
        self.expect_type_close()?;
        if args.is_empty() {
            return Err(self.error("`<>` needs at least one type or const argument"));
        }
        Ok(args)
    }

    /// `type Name<T> = Shape<Element>;` or `type Name<T> = enum { ... };` after `type`.
    fn type_alias(&mut self) -> Result<TypeAlias, ParseError> {
        let name = self.ident("a type name")?;
        if !name.value.starts_with(|c: char| c.is_ascii_uppercase()) {
            return Err(ParseError {
                span: name.span,
                message: format!(
                    "type name `{}` must start with an uppercase letter",
                    name.value
                ),
            });
        }
        let generics = self.generic_params()?;
        self.expect_punct("=")?;
        let (target, payload_enum) = if self.is_keyword("enum") {
            self.enum_variants()?
        } else {
            if !generics.is_empty() {
                return Err(ParseError {
                    span: name.span,
                    message: "generic parameters on `type` are supported on `enum` declarations"
                        .into(),
                });
            }
            (self.port_type()?, None)
        };
        self.expect_punct(";")?;
        Ok(TypeAlias {
            name,
            generics,
            target,
            payload_enum,
            origin: None,
        })
    }

    /// `enum { Idle, Walk }` (unit-only -> `Type::Int`) or payloaded
    /// `enum { Miss, Circle(Float), Node { id: Int; dist: Float; } }`.
    fn enum_variants(
        &mut self,
    ) -> Result<(Spanned<String>, Option<Vec<crate::EnumVariantDecl>>), ParseError> {
        let span = self.span();
        self.next();
        self.expect_punct("{")?;
        let mut variants: Vec<crate::EnumVariantDecl> = Vec::new();
        while !self.is_punct("}") {
            let variant = self.ident("a variant's name")?;
            if !variant.value.starts_with(|c: char| c.is_ascii_uppercase()) {
                return Err(ParseError {
                    span: variant.span,
                    message: format!(
                        "variant `{}` must start with an uppercase letter",
                        variant.value
                    ),
                });
            }
            if variants.iter().any(|v| v.name.value == variant.value) {
                return Err(ParseError {
                    span: variant.span,
                    message: format!("variant `{}` is named twice", variant.value),
                });
            }
            let payload = if self.eat_punct("(") {
                let mut tys = Vec::new();
                while !self.is_punct(")") {
                    tys.push(self.type_name()?);
                    if !self.eat_punct(",") {
                        break;
                    }
                }
                self.expect_punct(")")?;
                if tys.is_empty() {
                    return Err(ParseError {
                        span: variant.span,
                        message: format!(
                            "tuple variant `{}` needs at least one type; omit `()` for a unit variant",
                            variant.value
                        ),
                    });
                }
                crate::EnumPayload::Tuple(tys)
            } else if self.eat_punct("{") {
                let mut fields: Vec<(Spanned<String>, Spanned<String>)> = Vec::new();
                while !self.is_punct("}") {
                    let field = self.ident("a field name")?;
                    if fields.iter().any(|(existing, _)| existing.value == field.value) {
                        return Err(ParseError {
                            span: field.span,
                            message: format!(
                                "field `{}` is declared twice in variant `{}`",
                                field.value, variant.value
                            ),
                        });
                    }
                    self.expect_punct(":")?;
                    let ty = self.type_name()?;
                    fields.push((field, ty));
                    if !self.eat_punct(";") && !self.eat_punct(",") && !self.is_punct("}") {
                        return Err(self.unexpected("`;` or `,` between variant fields"));
                    }
                }
                self.expect_punct("}")?;
                if fields.is_empty() {
                    return Err(ParseError {
                        span: variant.span,
                        message: format!(
                            "struct variant `{}` needs at least one field; omit `{{}}` for a unit variant",
                            variant.value
                        ),
                    });
                }
                crate::EnumPayload::Struct(fields)
            } else {
                crate::EnumPayload::Unit
            };
            // Its discriminant as written, else one past the variant before it.
            let (tag, at) = if self.eat_punct("=") {
                self.arm_value()?
            } else {
                let after = match variants.last() {
                    Some(prev) => prev.tag.checked_add(1).ok_or_else(|| ParseError {
                        span: variant.span,
                        message: format!(
                            "variant `{}` would be one past the largest Int; write its number",
                            variant.value
                        ),
                    })?,
                    None => 0,
                };
                (after, variant.span)
            };
            if let Some(other) = variants.iter().find(|v| v.tag == tag) {
                return Err(ParseError {
                    span: at,
                    message: format!(
                        "variant `{}` is {tag}, as `{}` is; each variant is its own number",
                        variant.value, other.name.value
                    ),
                });
            }
            variants.push(crate::EnumVariantDecl {
                name: variant,
                tag,
                payload,
            });
            if !self.eat_punct(",") && !self.is_punct("}") {
                return Err(self.unexpected("`,` between variants"));
            }
        }
        self.next();
        if variants.is_empty() {
            return Err(ParseError {
                span,
                message: "an enum names at least one variant".into(),
            });
        }
        let has_payload = variants
            .iter()
            .any(|v| !matches!(v.payload, crate::EnumPayload::Unit));
        if has_payload {
            let summary = TypeAlias::format_payload_enum(&variants);
            Ok((Spanned { value: summary, span }, Some(variants)))
        } else {
            let written: Vec<String> = variants
                .iter()
                .map(|v| format!("{} = {}", v.name.value, v.tag))
                .collect();
            Ok((
                Spanned {
                    value: format!("enum {{ {} }}", written.join(", ")),
                    span,
                },
                None,
            ))
        }
    }

    /// A port type as written (`Name`, `Rows<Element>`), a function parameter
    /// type (`fn(T, U) -> R`), or a value type (`[T; N]`, `(A, B)`, `Pair<Int, Float>`).
    fn port_type(&mut self) -> Result<Spanned<String>, ParseError> {
        if self.is_keyword("fn")
            && matches!(
                self.tokens.get(self.position + 1).map(|l| &l.token),
                Some(Token::Punct("("))
            )
        {
            let span = self.next().1;
            self.expect_punct("(")?;
            let mut params = Vec::new();
            while !self.is_punct(")") {
                let ty = self.nested(|p| {
                    p.deeper()?;
                    p.type_name()
                })?;
                params.push(ty.value);
                if !self.eat_punct(",") {
                    break;
                }
            }
            self.expect_punct(")")?;
            self.expect_punct("->")?;
            let ret = self.nested(|p| {
                p.deeper()?;
                p.type_name()
            })?;
            return Ok(Spanned {
                value: format!("fn({}) -> {}", params.join(", "), ret.value),
                span,
            });
        }
        if self.is_punct("[") || self.is_punct("(") {
            return self.type_name();
        }
        let mut ty = self.name("a type")?;
        if self.is_punct("<") {
            self.next();
            if matches!(ty.value.as_str(), "Rows" | "Grid" | "Volume" | "Field") {
                let element = self.nested(|p| {
                    p.deeper()?;
                    p.type_name()
                })?;
                // A narrower scalar storage: `Grid<Vec4 as unorm8>`.
                let kept = if self.is_keyword("as") {
                    self.next();
                    let encoding = self.ident("an encoding after `as`")?;
                    format!(" as {}", encoding.value)
                } else {
                    String::new()
                };
                self.expect_type_close()?;
                ty.value = format!("{}<{}{kept}>", ty.value, element.value);
            } else {
                let args = self.generic_type_args()?;
                ty.value = format!("{}<{}>", ty.value, args.join(", "));
            }
        }
        Ok(ty)
    }

    /// A value type: `Name`, `Name<T, 64>`, `[Type; N]`, or tuple `(A, B, ...)`.
    fn type_name(&mut self) -> Result<Spanned<String>, ParseError> {
        if self.is_punct("(") {
            let span = self.next().1;
            let first = self.nested(|p| {
                p.deeper()?;
                p.type_name()
            })?;
            if self.eat_punct(",") {
                let mut parts = vec![first.value];
                while !self.is_punct(")") {
                    let elem = self.nested(|p| {
                        p.deeper()?;
                        p.type_name()
                    })?;
                    parts.push(elem.value);
                    if !self.eat_punct(",") {
                        break;
                    }
                }
                self.expect_punct(")")?;
                if parts.len() < 2 {
                    return Err(ParseError {
                        span,
                        message: "a tuple type has at least two elements, `(A, B)`".into(),
                    });
                }
                return Ok(Spanned {
                    value: format!("({})", parts.join(", ")),
                    span,
                });
            }
            self.expect_punct(")")?;
            return Ok(first);
        }
        if !self.is_punct("[") {
            let mut ty = self.name("a type")?;
            if self.is_punct("<") {
                self.next();
                let args = self.generic_type_args()?;
                ty.value = format!("{}<{}>", ty.value, args.join(", "));
            }
            return Ok(ty);
        }
        let span = self.next().1;
        let element = self.nested(|p| {
            p.deeper()?;
            p.type_name()
        })?;
        self.expect_punct(";")?;
        let count = match self.next() {
            (Token::Int(count), _) if count > 0 => count.to_string(),
            (Token::Ident(name), _) if !RESERVED.contains(&name.as_str()) => name,
            (token, span) => {
                return Err(ParseError {
                    span,
                    message: format!(
                        "an array type is `[Type; count]` with a positive count or `const` parameter, found {}",
                        token.describe()
                    ),
                });
            }
        };
        self.expect_punct("]")?;
        Ok(Spanned {
            value: format!("[{}; {count}]", element.value),
            span,
        })
    }

    fn struct_decl(&mut self) -> Result<StructDecl, ParseError> {
        let name = self.ident("a struct name")?;
        if !name.value.starts_with(|c: char| c.is_ascii_uppercase()) {
            return Err(ParseError {
                span: name.span,
                message: format!(
                    "struct names start with an uppercase letter; `{}` does not",
                    name.value
                ),
            });
        }
        let generics = self.generic_params()?;
        self.expect_punct("{")?;
        let mut fields = Vec::new();
        while !self.is_punct("}") {
            let field = self.ident("a field name")?;
            self.expect_punct(":")?;
            let ty = self.type_name()?;
            self.expect_punct(";")?;
            fields.push((field, ty));
        }
        self.expect_punct("}")?;
        Ok(StructDecl {
            name,
            generics,
            fields,
            origin: None,
        })
    }

    /// `Name { ..base, field: expr, nested.field: expr, ... }` after the name was consumed.
    fn struct_literal(&mut self, name: Spanned<String>) -> Result<Expr, ParseError> {
        let span = name.span;
        self.expect_punct("{")?;
        let mut base = None;
        if self.is_punct("..") {
            self.next();
            base = Some(Box::new(self.expr()?));
            if !self.eat_punct(",") && !self.is_punct("}") {
                return Err(self.unexpected("`,` or `}` after `..base`"));
            }
        }
        let mut fields = Vec::new();
        while !self.is_punct("}") {
            let mut field = self.ident("a field name")?;
            while self.eat_punct(".") {
                let sub = match self.peek() {
                    &Token::Int(k) if k >= 0 => {
                        let (_, s) = self.next();
                        Spanned {
                            value: k.to_string(),
                            span: s,
                        }
                    }
                    _ => self.ident("a nested field name")?,
                };
                field.value.push('.');
                field.value.push_str(&sub.value);
            }
            self.expect_punct(":")?;
            let value = self.expr()?;
            fields.push((field, value));
            if !self.eat_punct(",") {
                break;
            }
        }
        self.expect_punct("}")?;
        Ok(Expr {
            kind: ExprKind::Struct { name, base, fields },
            span,
        })
    }

    /// `name: kernel [id] { ... }` or `name: id@version { members }` after
    /// the `node` keyword.
    fn node(&mut self) -> Result<NodeDecl, ParseError> {
        // Any word names a node, a keyword too.
        let name = self.raw_ident("a node name")?;
        self.expect_punct(":")?;
        // `kernel` and `graph` begin a node's kind; followed by `.` they
        // begin a Kernel's id.
        let dotted = matches!(
            self.tokens.get(self.position + 1).map(|l| &l.token),
            Some(Token::Punct("."))
        );
        if self.is_keyword("kernel") && !dotted {
            let start = self.start();
            let kernel = self.kernel(true, Vec::new(), start)?;
            return Ok(NodeDecl {
                name,
                kind: NodeKind::Inline(Box::new(kernel)),
                members: Vec::new(),
            });
        }
        // A capitalized word is a type to fill; a Kernel id is lowercase.
        if let Token::Ident(word) = self.peek()
            && word.starts_with(|c: char| c.is_ascii_uppercase())
            && matches!(
                self.tokens.get(self.position + 1).map(|l| &l.token),
                Some(Token::Punct("{") | Token::Punct("<"))
            )
        {
            let ty = self.port_type()?;
            // `Rows<E> fields "dir/"`: Field files of that element.
            if self.is_keyword("fields") {
                self.next();
                let (token, span) = self.next();
                let Token::Str(path) = token else {
                    return Err(ParseError {
                        span,
                        message: format!(
                            "`fields` needs a quoted path to a directory, found {}",
                            token.describe()
                        ),
                    });
                };
                let members = self.node_members()?;
                return Ok(NodeDecl {
                    name,
                    kind: NodeKind::Fields {
                        ty,
                        dir: Spanned { value: path, span },
                    },
                    members,
                });
            }
            let members = self.node_members()?;
            return Ok(NodeDecl {
                name,
                kind: NodeKind::Fill(ty),
                members,
            });
        }
        if self.is_keyword("graph") && !dotted {
            self.next();
            let (token, span) = self.next();
            let Token::Str(path) = token else {
                return Err(ParseError {
                    span,
                    message: format!("`graph` needs a quoted path, found {}", token.describe()),
                });
            };
            let members = self.node_members()?;
            return Ok(NodeDecl {
                name,
                kind: NodeKind::SubGraph(Spanned { value: path, span }),
                members,
            });
        }
        if self.is_keyword("font") && !dotted {
            self.next();
            let (token, span) = self.next();
            let Token::Str(path) = token else {
                return Err(ParseError {
                    span,
                    message: format!(
                        "`font` needs a quoted path to a font file, found {}",
                        token.describe()
                    ),
                });
            };
            let members = self.node_members()?;
            return Ok(NodeDecl {
                name,
                kind: NodeKind::Font(Spanned { value: path, span }),
                members,
            });
        }
        if self.is_keyword("files") && !dotted {
            self.next();
            let (token, span) = self.next();
            let Token::Str(path) = token else {
                return Err(ParseError {
                    span,
                    message: format!(
                        "`files` needs a quoted path to a directory, found {}",
                        token.describe()
                    ),
                });
            };
            let members = self.node_members()?;
            return Ok(NodeDecl {
                name,
                kind: NodeKind::Files(Spanned { value: path, span }),
                members,
            });
        }
        if self.is_keyword("grad") && !dotted {
            self.next();
            let members = self.node_members()?;
            return Ok(NodeDecl {
                name,
                kind: NodeKind::Grad,
                members,
            });
        }
        let mut kernel = self.dotted_name("a kernel id")?;
        self.expect_punct("@")?;
        match self.next() {
            (Token::Int(version), _) => kernel.value = format!("{}@{version}", kernel.value),
            (token, span) => {
                return Err(ParseError {
                    span,
                    message: format!("expected a version number, found {}", token.describe()),
                });
            }
        }
        let members = self.node_members()?;
        Ok(NodeDecl {
            name,
            kind: NodeKind::Reference(kernel),
            members,
        })
    }

    fn node_members(&mut self) -> Result<Vec<NodeMember>, ParseError> {
        let open = self.start();
        self.expect_punct("{")?;
        let mut members = Vec::new();
        let mut written = Vec::new();
        while !self.is_punct("}") {
            let start = self.start();
            let member = self.node_member()?;
            let name = match &member {
                NodeMember::Set(name, _)
                | NodeMember::Bind(name, _)
                | NodeMember::Carry(name, _)
                | NodeMember::Previous { port: name, .. } => name.value.clone(),
            };
            written.push(NodeMemberAt {
                name,
                range: start..self.previous_end(),
            });
            members.push(member);
        }
        let close = self.start();
        self.expect_punct("}")?;
        self.block = Some(NodeBlock {
            open,
            close,
            members: written,
        });
        Ok(members)
    }

    /// One member of a node's block, its `;` included.
    fn node_member(&mut self) -> Result<NodeMember, ParseError> {
        let port = self.ident("a parameter or port name")?;
        if port.value == "carry"
            && !(self.is_punct("=") || self.is_punct("<-") || self.is_punct("<~"))
        {
            let carried = self.ident("a port to carry")?;
            self.expect_punct("<-")?;
            let output = self.ident("an output to carry from")?;
            self.expect_punct(";")?;
            return Ok(NodeMember::Carry(carried, output));
        }
        if self.eat_punct("=") {
            let value = self.expr()?;
            self.expect_punct(";")?;
            Ok(NodeMember::Set(port, value))
        } else if self.eat_punct("<-") {
            let source = self.source_ref()?;
            self.expect_punct(";")?;
            Ok(NodeMember::Bind(port, source))
        } else if self.eat_punct("<~") {
            let source = self.source_ref()?;
            self.keyword("from")?;
            let initial = self.source_ref()?;
            let migration = self.migration()?;
            self.expect_punct(";")?;
            Ok(NodeMember::Previous {
                port,
                source,
                initial,
                migration,
            })
        } else {
            Err(self.unexpected("`=`, `<-`, or `<~`"))
        }
    }

    /// `name@version { language = N; ir = N; }` after `package`, each
    /// minimum version named once.
    fn package(&mut self) -> Result<PackageDecl, ParseError> {
        let mut id = self.dotted_name("a package name")?;
        self.expect_punct("@")?;
        match self.next() {
            (Token::Int(version), _) => id.value = format!("{}@{version}", id.value),
            (token, span) => {
                return Err(ParseError {
                    span,
                    message: format!("expected a version number, found {}", token.describe()),
                });
            }
        }
        self.expect_punct("{")?;
        let (mut language, mut ir) = (None, None);
        while !self.is_punct("}") {
            let key = self.raw_ident("`language` or `ir`")?;
            self.expect_punct("=")?;
            let (token, span) = self.next();
            let Token::Int(version) = token else {
                return Err(ParseError {
                    span,
                    message: format!(
                        "`{}` needs a version number, found {}",
                        key.value,
                        token.describe()
                    ),
                });
            };
            self.expect_punct(";")?;
            let slot = match key.value.as_str() {
                "language" => &mut language,
                "ir" => &mut ir,
                other => {
                    return Err(ParseError {
                        span: key.span,
                        message: format!("a package needs `language` and `ir`, not `{other}`"),
                    });
                }
            };
            if slot.is_some() {
                return Err(ParseError {
                    span: key.span,
                    message: format!("`{}` is given twice", key.value),
                });
            }
            *slot = Some(version as u32);
        }
        self.expect_punct("}")?;
        let (Some(language), Some(ir)) = (language, ir) else {
            return Err(self.error("a package names the `language` and `ir` versions it needs"));
        };
        Ok(PackageDecl { id, language, ir })
    }

    /// An optional `migrate kernel.id@version` after a `<~` binding.
    fn migration(&mut self) -> Result<Option<Spanned<String>>, ParseError> {
        if !self.is_keyword("migrate") {
            return Ok(None);
        }
        self.next();
        let mut kernel = self.dotted_name("a migration kernel id")?;
        self.expect_punct("@")?;
        match self.next() {
            (Token::Int(version), _) => kernel.value = format!("{}@{version}", kernel.value),
            (token, span) => {
                return Err(ParseError {
                    span,
                    message: format!("expected a version number, found {}", token.describe()),
                });
            }
        }
        Ok(Some(kernel))
    }

    fn source_ref(&mut self) -> Result<SourceRef, ParseError> {
        // A node named by a keyword is read here as declared.
        let first = self.raw_ident("a source")?;
        if self.eat_punct(".") {
            let port = self.raw_ident("an output port")?;
            Ok(SourceRef {
                node: Some(first.value),
                name: port.value,
                span: first.span,
            })
        } else {
            Ok(SourceRef {
                node: None,
                name: first.value,
                span: first.span,
            })
        }
    }

    fn requires(&mut self) -> Result<Vec<Spanned<String>>, ParseError> {
        self.expect_punct("{")?;
        let mut names = Vec::new();
        while !self.is_punct("}") {
            names.push(self.dotted_name("a capability name")?);
            self.expect_punct(";")?;
        }
        self.expect_punct("}")?;
        Ok(names)
    }

    /// `name: Type;`, or with `wired`, optionally `name: Type <- source;` or
    /// `name: Type <~ source from initial;`.
    fn port(&mut self, wired: bool, annotations: Vec<Annotation>) -> Result<PortDecl, ParseError> {
        let name = self.ident("a port name")?;
        self.expect_punct(":")?;
        let ty = self.port_type()?;
        let binding_start = self.start();
        let binding = if wired && self.eat_punct("<-") {
            Some(BindingDecl::Now(self.source_ref()?))
        } else if wired && self.eat_punct("<~") {
            let source = self.source_ref()?;
            self.keyword("from")?;
            let initial = self.source_ref()?;
            let migration = self.migration()?;
            Some(BindingDecl::Previous {
                source,
                initial,
                migration,
            })
        } else {
            None
        };
        let binding_range = binding
            .is_some()
            .then(|| binding_start..self.previous_end());
        let mut file = None;
        let mut text = None;
        let mut frames = None;
        let mut bytes = None;
        let mut checks = None;
        let mut files = None;
        let mut outline = None;
        let mut device = None;
        if !wired && self.eat_punct("=") {
            // A bare name is a Host device; the words before a quoted path
            // say how the file is read.
            let named = match self.peek() {
                Token::Ident(word)
                    if !matches!(
                        word.as_str(),
                        "text" | "frames" | "bytes" | "checks" | "files" | "outline"
                    ) =>
                {
                    Some(word.clone())
                }
                _ => None,
            };
            if let Some(name) = named {
                let (_, span) = self.next();
                device = Some(Spanned { value: name, span });
            } else {
                let as_text = self.is_keyword("text");
                let as_frames = self.is_keyword("frames");
                let as_bytes = self.is_keyword("bytes");
                let as_checks = self.is_keyword("checks");
                let as_files = self.is_keyword("files");
                let as_outline = self.is_keyword("outline");
                if as_text || as_frames || as_bytes || as_checks || as_files || as_outline {
                    self.next();
                }
                let (token, span) = self.next();
                let Token::Str(value) = token else {
                    return Err(ParseError {
                        span,
                        message: format!(
                            "an input's value is a quoted path, `text` and a quoted string, `frames`, a quoted directory and `at` a rate, `bytes` and a quoted path, `checks` or `outline` and a quoted path, `files` and a quoted directory, or a Host device by its name (`clipboard`, `progress`), found {}",
                            token.describe()
                        ),
                    });
                };
                if as_frames {
                    self.keyword("at")?;
                    let rate = match self.next() {
                        (Token::Int(rate), _) if rate > 0 => rate as u32,
                        (token, span) => {
                            return Err(ParseError {
                                span,
                                message: format!(
                                    "`frames` are read `at` a whole number of frames a second, found {}",
                                    token.describe()
                                ),
                            });
                        }
                    };
                    frames = Some(FramesDecl {
                        dir: Spanned { value, span },
                        rate,
                    });
                } else if as_text {
                    text = Some(Spanned { value, span });
                } else if as_bytes {
                    bytes = Some(Spanned { value, span });
                } else if as_checks {
                    checks = Some(Spanned { value, span });
                } else if as_files {
                    files = Some(Spanned { value, span });
                } else if as_outline {
                    outline = Some(Spanned { value, span });
                } else {
                    file = Some(Spanned { value, span });
                }
            }
        }
        // `else source`: read while the file is unreadable.
        let otherwise = if (file.is_some() || bytes.is_some()) && self.is_keyword("else") {
            self.next();
            Some(self.source_ref()?)
        } else {
            None
        };
        self.expect_punct(";")?;
        Ok(PortDecl {
            annotations,
            name,
            ty,
            binding,
            file,
            text,
            frames,
            bytes,
            checks,
            files,
            outline,
            device,
            otherwise,
            binding_range,
        })
    }

    fn param(&mut self, annotations: Vec<Annotation>) -> Result<ParamDecl, ParseError> {
        let name = self.ident("a parameter name")?;
        self.expect_punct(":")?;
        let ty = self.type_name()?;
        self.expect_punct("=")?;
        let default_start = self.start();
        let default = self.expr()?;
        let default_range = default_start..self.previous_end();
        self.expect_punct(";")?;
        Ok(ParamDecl {
            annotations,
            name,
            ty,
            default,
            default_range,
        })
    }

    fn function(&mut self) -> Result<FnDecl, ParseError> {
        // Any word but a reserved one names a function, so `scatter(n,
        // seed)` reads as a call anywhere.
        let name = self.ident("a function name")?;
        // Type and const parameters; each call lowers its own instance.
        let generics = self.generic_params()?;
        self.expect_punct("(")?;
        let mut args = Vec::new();
        while !self.is_punct(")") {
            let arg = self.ident("an argument name")?;
            self.expect_punct(":")?;
            // A value type, function parameter type, or port type.
            let ty = self.port_type()?;
            args.push((arg, ty));
            if !self.eat_punct(",") {
                break;
            }
        }
        self.expect_punct(")")?;
        self.expect_punct("->")?;
        let ret = self.type_name()?;
        let mut requires = Vec::new();
        let mut ensures = Vec::new();
        while !self.is_punct("{") {
            if self.is_keyword("requires") {
                self.next();
                let cspan = self.span();
                let cstart = self.start();
                let expr = self.expr()?;
                let cend = self.previous_end();
                let text = self.source[cstart..cend].trim().to_owned();
                requires.push((
                    Spanned {
                        value: text,
                        span: cspan,
                    },
                    expr,
                ));
            } else if self.is_keyword("ensures") {
                self.next();
                let cspan = self.span();
                let cstart = self.start();
                let expr = self.expr()?;
                let cend = self.previous_end();
                let text = self.source[cstart..cend].trim().to_owned();
                ensures.push((
                    Spanned {
                        value: text,
                        span: cspan,
                    },
                    expr,
                ));
            } else {
                break;
            }
        }
        let body = self.block()?;
        Ok(FnDecl {
            name,
            generics,
            args,
            ret,
            requires,
            ensures,
            body: std::sync::Arc::new(body),
            origin: None,
        })
    }

    /// A `match` arm's body: a block, or a bare expression.
    fn arm_body(&mut self) -> Result<Block, ParseError> {
        if self.is_punct("{") {
            self.block()
        } else {
            Ok(Block {
                lets: Vec::new(),
                result: self.expr()?,
            })
        }
    }

    fn block(&mut self) -> Result<Block, ParseError> {
        // `{ color: c, depth: d }` is a record of outputs; no statement
        // begins with `name:`.
        if self.at_record() {
            let result = self.record_literal()?;
            return Ok(Block {
                lets: Vec::new(),
                result,
            });
        }
        self.expect_punct("{")?;
        self.block_body()
    }

    /// Whether a `{` here opens a record of outputs: `{ name:`.
    fn at_record(&self) -> bool {
        let token = |offset: usize| self.tokens.get(self.position + offset).map(|l| &l.token);
        matches!(token(0), Some(Token::Punct("{")))
            && matches!(token(1), Some(Token::Ident(name)) if !RESERVED.contains(&name.as_str()))
            && matches!(token(2), Some(Token::Punct(":")))
    }

    /// Whether the `{` at `pos` begins a struct literal (`{ ..base, ... }`,
    /// `{ field: ... }`, or `{ a.b: ... }`) rather than a statement block
    /// following an uppercase identifier (`loop N { ... }`, `if FLAG { ... }`).
    fn at_struct_literal_at(&self, pos: usize) -> bool {
        let token = |at: usize| self.tokens.get(at).map(|l| &l.token);
        if !matches!(token(pos), Some(Token::Punct("{"))) {
            return false;
        }
        if matches!(token(pos + 1), Some(Token::Punct(".."))) {
            return true;
        }
        let mut cursor = pos + 1;
        if !matches!(token(cursor), Some(Token::Ident(name)) if !RESERVED.contains(&name.as_str())) {
            return false;
        }
        cursor += 1;
        while matches!(token(cursor), Some(Token::Punct("."))) {
            cursor += 1;
            if matches!(token(cursor), Some(Token::Ident(_) | Token::Int(_))) {
                cursor += 1;
            } else {
                return false;
            }
        }
        matches!(token(cursor), Some(Token::Punct(":")))
    }

    /// `{ name: expr, ... }`, a Kernel's outputs by name.
    fn record_literal(&mut self) -> Result<Expr, ParseError> {
        let span = self.expect_punct("{")?;
        let mut fields = Vec::new();
        while !self.is_punct("}") {
            let field = self.ident("an output name")?;
            self.expect_punct(":")?;
            let value = self.expr()?;
            fields.push((field, value));
            if !self.eat_punct(",") {
                break;
            }
        }
        self.expect_punct("}")?;
        Ok(Expr {
            kind: ExprKind::Record(fields),
            span,
        })
    }

    /// One `match` arm value or range: `3`, `-1`, `0..8` (exclusive),
    /// `0..=7` (inclusive). A range is spread into its values, so a value
    /// listed twice is still caught.
    fn arm_values(&mut self, values: &mut Vec<Spanned<i32>>) -> Result<(), ParseError> {
        let (first, span) = self.arm_value()?;
        let inclusive = self.is_punct("..=");
        if !inclusive && !self.is_punct("..") {
            values.push(Spanned { value: first, span });
            return Ok(());
        }
        self.next();
        let (end, end_span) = self.arm_value()?;
        let last = if inclusive { end } else { end - 1 };
        let count = i64::from(last) - i64::from(first) + 1;
        if count < 1 {
            return Err(ParseError {
                span,
                message: format!(
                    "`{first}..{}{end}` holds no values; a range runs upwards",
                    if inclusive { "=" } else { "" }
                ),
            });
        }
        if count > Self::RANGE_LIMIT {
            return Err(ParseError {
                span: end_span,
                message: format!(
                    "a `match` range holds at most {} values, this one holds {count}; \
                     an `if` on the bounds is the form for a wider one",
                    Self::RANGE_LIMIT
                ),
            });
        }
        for value in first..=last {
            values.push(Spanned { value, span });
        }
        Ok(())
    }

    /// Whether a `match` arm names an enum's variant next: `Phase.Walk` or `Option<Float>.Some`.
    fn is_variant(&self) -> bool {
        let Token::Ident(name) = self.peek() else {
            return false;
        };
        if name == "_" {
            return false;
        }
        match self.tokens.get(self.position + 1).map(|t| &t.token) {
            Some(Token::Punct(".")) => true,
            Some(Token::Punct("<")) => {
                // Scan balanced `<...>` and check whether `.` immediately follows.
                let mut depth = 0usize;
                let mut idx = self.position + 1;
                while let Some(lex) = self.tokens.get(idx) {
                    match &lex.token {
                        Token::Punct("<") => depth += 1,
                        Token::Punct(">") => {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                return self
                                    .tokens
                                    .get(idx + 1)
                                    .is_some_and(|t| t.token == Token::Punct("."));
                            }
                        }
                        Token::Punct(">>") => {
                            depth = depth.saturating_sub(2);
                            if depth == 0 {
                                return self
                                    .tokens
                                    .get(idx + 1)
                                    .is_some_and(|t| t.token == Token::Punct("."));
                            }
                        }
                        Token::Punct(">>>") => {
                            depth = depth.saturating_sub(3);
                            if depth == 0 {
                                return self
                                    .tokens
                                    .get(idx + 1)
                                    .is_some_and(|t| t.token == Token::Punct("."));
                            }
                        }
                        Token::Eof | Token::Punct(";") | Token::Punct("{") | Token::Punct("=>") => {
                            return false;
                        }
                        _ => {}
                    }
                    idx += 1;
                }
                false
            }
            _ => false,
        }
    }

    /// An enum's variant as a `match` arm names it: `Phase.Walk` or `Option<Float>.Some`.
    fn variant(&mut self) -> Result<(Spanned<String>, Spanned<String>), ParseError> {
        let mut name = self.name("an enum's name")?;
        if self.eat_punct("<") {
            let args = self.generic_type_args()?;
            name.value = format!("{}<{}>", name.value, args.join(", "));
        }
        self.expect_punct(".")?;
        let variant = self.ident("a variant's name")?;
        Ok((name, variant))
    }

    /// Parses one `match` arm pattern: integer values/ranges, unit variants
    /// (`A.X | A.Y`), or a single destructured payloaded variant (`Hit.Circle(r)`
    /// or `Hit.Node { id, dist: d }`).
    #[allow(clippy::type_complexity)]
    fn match_arm_pattern(
        &mut self,
    ) -> Result<
        (
            Vec<Spanned<i32>>,
            Vec<(Spanned<String>, Spanned<String>)>,
            crate::VariantBindings,
        ),
        ParseError,
    > {
        let mut values = Vec::new();
        let mut variants = Vec::new();
        let mut bindings = crate::VariantBindings::Unit;
        loop {
            if self.is_variant() {
                let (enum_name, variant) = self.variant()?;
                if self.eat_punct("(") {
                    if !values.is_empty() || !variants.is_empty() {
                        return Err(ParseError {
                            span: variant.span,
                            message: "payload bindings cannot be combined with `|` in one match arm; write separate arms".into(),
                        });
                    }
                    let mut names = Vec::new();
                    while !self.is_punct(")") {
                        names.push(self.ident("a binding name")?);
                        if !self.eat_punct(",") {
                            break;
                        }
                    }
                    self.expect_punct(")")?;
                    if names.is_empty() {
                        return Err(ParseError {
                            span: variant.span,
                            message: "tuple variant pattern needs at least one binding, e.g. `Variant(x)` or `Variant(_)`".into(),
                        });
                    }
                    variants.push((enum_name, variant));
                    bindings = crate::VariantBindings::Tuple(names);
                    if self.is_punct("|") {
                        return Err(self.error(
                            "payload bindings cannot be combined with `|` in one match arm; write separate arms",
                        ));
                    }
                    break;
                } else if self.eat_punct("{") {
                    if !values.is_empty() || !variants.is_empty() {
                        return Err(ParseError {
                            span: variant.span,
                            message: "payload bindings cannot be combined with `|` in one match arm; write separate arms".into(),
                        });
                    }
                    let mut fields = Vec::new();
                    while !self.is_punct("}") {
                        let field = self.ident("a field name")?;
                        let binding = if self.eat_punct(":") {
                            self.ident("a binding name")?
                        } else {
                            field.clone()
                        };
                        fields.push((field, binding));
                        if !self.eat_punct(",") && !self.eat_punct(";") {
                            break;
                        }
                    }
                    self.expect_punct("}")?;
                    variants.push((enum_name, variant));
                    bindings = crate::VariantBindings::Struct(fields);
                    if self.is_punct("|") {
                        return Err(self.error(
                            "payload bindings cannot be combined with `|` in one match arm; write separate arms",
                        ));
                    }
                    break;
                } else {
                    variants.push((enum_name, variant));
                }
            } else {
                self.arm_values(&mut values)?;
            }
            if !self.eat_punct("|") {
                break;
            }
        }
        Ok((values, variants, bindings))
    }

    /// An integer as a `match` arm writes it, `7` or `-1`.
    fn arm_value(&mut self) -> Result<(i32, Span), ParseError> {
        let negative = self.eat_punct("-");
        match self.next() {
            (Token::Int(value), span) => {
                let value = if negative { -value } else { value };
                let value = i32::try_from(value).map_err(|_| ParseError {
                    span,
                    message: format!("a `match` arm takes an `Int`, and {value} does not fit"),
                })?;
                Ok((value, span))
            }
            (token, span) => Err(ParseError {
                span,
                message: format!(
                    "a `match` arm takes integer values, a range of them, an enum's variants (`Phase.Walk`), or `_`, found {}",
                    token.describe()
                ),
            }),
        }
    }

    /// `let { x, y } = value;` / `var { x, y: top } = value;`: the value read
    /// once, then one binding per field.
    fn destructure(
        &mut self,
        lets: &mut Vec<(Spanned<String>, Expr)>,
        mutable: bool,
    ) -> Result<(), ParseError> {
        let span = self.expect_punct("{")?;
        let mut fields: Vec<(Spanned<String>, Spanned<String>)> = Vec::new();
        while !self.is_punct("}") {
            let field = self.ident("a field name")?;
            let binding = if self.eat_punct(":") {
                self.ident("a binding name")?
            } else {
                field.clone()
            };
            fields.push((field, binding));
            if !self.eat_punct(",") {
                break;
            }
        }
        self.expect_punct("}")?;
        if fields.is_empty() {
            return Err(ParseError {
                span,
                message: if mutable {
                    "a `var { }` names at least one field".into()
                } else {
                    "a `let { }` names at least one field".into()
                },
            });
        }
        self.expect_punct("=")?;
        let value = self.expr()?;
        self.expect_punct(";")?;
        // A non-name value is bound first, so it is read once.
        let source = match &value.kind {
            ExprKind::Name(name) if !mutable => Spanned {
                value: name.clone(),
                span: value.span,
            },
            _ => {
                let name = Spanned {
                    value: format!("${}", self.temporaries),
                    span: value.span,
                };
                self.temporaries += 1;
                lets.push((name.clone(), value));
                name
            }
        };
        for (field, binding) in fields {
            let read = Expr {
                kind: ExprKind::Member(
                    Box::new(Expr {
                        kind: ExprKind::Name(source.value.clone()),
                        span: source.span,
                    }),
                    field.value,
                ),
                span: field.span,
            };
            if mutable {
                let bspan = binding.span;
                lets.push((
                    Spanned {
                        value: "_".to_owned(),
                        span: bspan,
                    },
                    Expr {
                        kind: ExprKind::VarDecl {
                            name: binding,
                            ty: None,
                            value: Box::new(read),
                        },
                        span: bspan,
                    },
                ));
            } else {
                lets.push((binding, read));
            }
        }
        Ok(())
    }

    /// `let (a, b) = value;` / `var (a, b) = value;`: the tuple read once, then
    /// one binding per element (`_` skips an element).
    fn destructure_tuple(
        &mut self,
        lets: &mut Vec<(Spanned<String>, Expr)>,
        mutable: bool,
    ) -> Result<(), ParseError> {
        let span = self.expect_punct("(")?;
        let mut names: Vec<Spanned<String>> = Vec::new();
        while !self.is_punct(")") {
            let binding = self.ident("a binding name")?;
            names.push(binding);
            if !self.eat_punct(",") {
                break;
            }
        }
        self.expect_punct(")")?;
        if names.len() < 2 {
            return Err(ParseError {
                span,
                message: "tuple destructuring names at least two bindings, `(a, b)`".into(),
            });
        }
        self.expect_punct("=")?;
        let value = self.expr()?;
        self.expect_punct(";")?;
        let source = match &value.kind {
            ExprKind::Name(name) if !mutable => Spanned {
                value: name.clone(),
                span: value.span,
            },
            _ => {
                let name = Spanned {
                    value: format!("${}", self.temporaries),
                    span: value.span,
                };
                self.temporaries += 1;
                lets.push((name.clone(), value));
                name
            }
        };
        for (index, binding) in names.into_iter().enumerate() {
            if binding.value == "_" {
                continue;
            }
            let read = Expr {
                kind: ExprKind::Member(
                    Box::new(Expr {
                        kind: ExprKind::Name(source.value.clone()),
                        span: source.span,
                    }),
                    index.to_string(),
                ),
                span: binding.span,
            };
            if mutable {
                let bspan = binding.span;
                lets.push((
                    Spanned {
                        value: "_".to_owned(),
                        span: bspan,
                    },
                    Expr {
                        kind: ExprKind::VarDecl {
                            name: binding,
                            ty: None,
                            value: Box::new(read),
                        },
                        span: bspan,
                    },
                ));
            } else {
                lets.push((binding, read));
            }
        }
        Ok(())
    }

    fn block_body(&mut self) -> Result<Block, ParseError> {
        self.block_body_with(false).map(|(block, _)| block)
    }

    /// A block's body after its `{`, through its `}`. With `effects`, paths
    /// may reach `}` without giving a value, ending in [`ExprKind::Fall`];
    /// [`ArmKind`] tells the caller whether all, some, or no paths exit.
    fn block_body_with(&mut self, effects: bool) -> Result<(Block, ArmKind), ParseError> {
        self.nested(|parser| {
            parser.deeper()?;
            parser.block_body_level(effects)
        })
    }

    fn block_body_level(&mut self, effects: bool) -> Result<(Block, ArmKind), ParseError> {
        let mut lets = Vec::new();
        loop {
            if self.is_keyword("if") {
                let saved = self.position;
                let span = self.span();
                self.next();
                let condition = self.expr()?;
                let (then, then_kind) = self.effects_block()?;
                if then_kind == ArmKind::Value && self.is_keyword("else") {
                    // An `if` whose first arm gives a bare value and has an
                    // `else` is an expression (which may continue with `+`,
                    // `.field`, or `;`), reusing the arm read so far.
                    self.read_ifs
                        .insert(saved, (condition, then, self.position));
                    self.position = saved;
                } else {
                    let mut arms = vec![(condition, then, then_kind, span)];
                    let mut else_arm: Option<(Block, ArmKind, Span)> = None;
                    while self.is_keyword("else") {
                        let else_span = self.span();
                        self.next();
                        if self.is_keyword("if") {
                            let if_span = self.span();
                            self.next();
                            let cond = self.expr()?;
                            let (arm, kind) = self.effects_block()?;
                            arms.push((cond, arm, kind, if_span));
                        } else {
                            let (arm, kind) = self.effects_block()?;
                            else_arm = Some((arm, kind, else_span));
                            break;
                        }
                    }

                    let all_fall = arms.iter().all(|(_, _, kind, _)| *kind == ArmKind::Fall)
                        && else_arm
                            .as_ref()
                            .is_none_or(|(_, kind, _)| *kind == ArmKind::Fall);
                    if all_fall {
                        // Statements alone on every path; the block goes on.
                        let otherwise = else_arm.map_or_else(
                            || Block {
                                lets: Vec::new(),
                                result: Self::fall(span),
                            },
                            |(block, ..)| block,
                        );
                        let expr = Self::fold_ifs(arms, otherwise);
                        lets.push((
                            Spanned {
                                value: "_".to_owned(),
                                span,
                            },
                            expr,
                        ));
                        continue;
                    }

                    let has_fall = arms
                        .iter()
                        .any(|(_, _, kind, _)| matches!(kind, ArmKind::Fall | ArmKind::Partial))
                        || else_arm.as_ref().map_or(arms.len() > 1, |(_, kind, _)| {
                            matches!(kind, ArmKind::Fall | ArmKind::Partial)
                        });

                    if !has_fall {
                        if let Some((otherwise, else_kind, _)) = else_arm {
                            // Every arm exits or gives a value with an `else`:
                            // the block ends with this `if`.
                            let all_exit =
                                arms.iter().all(|(_, _, kind, _)| *kind == ArmKind::Exit)
                                    && else_kind == ArmKind::Exit;
                            let expr = Self::fold_ifs(arms, otherwise);
                            self.expect_punct("}")?;
                            return Ok((
                                Block { lets, result: expr },
                                if all_exit {
                                    ArmKind::Exit
                                } else {
                                    ArmKind::Value
                                },
                            ));
                        }
                        // A single-arm guard (`if c { return x; } <rest>`):
                        // the rest of the block is its other arm directly.
                        let (condition, then, then_kind, span) = arms.pop().expect("one arm");
                        let (otherwise, rest_kind) = self.block_body_with(effects)?;
                        if matches!(rest_kind, ArmKind::Fall | ArmKind::Partial) {
                            if then_kind == ArmKind::Value {
                                return Err(ParseError {
                                    span,
                                    message: "this `if` gives a value on some paths only; write `return ...;` (or `break ...;` in a loop) to exit early, or end the statement with `;`".to_owned(),
                                });
                            }
                            return Ok((
                                Block {
                                    lets,
                                    result: Expr {
                                        kind: ExprKind::If {
                                            condition: Box::new(condition),
                                            then: Box::new(then),
                                            otherwise: Box::new(otherwise),
                                        },
                                        span,
                                    },
                                },
                                ArmKind::Partial,
                            ));
                        }
                        let kind = if then_kind == ArmKind::Exit && rest_kind == ArmKind::Exit {
                            ArmKind::Exit
                        } else {
                            ArmKind::Value
                        };
                        return Ok((
                            Block {
                                lets,
                                result: Expr {
                                    kind: ExprKind::If {
                                        condition: Box::new(condition),
                                        then: Box::new(then),
                                        otherwise: Box::new(otherwise),
                                    },
                                    span,
                                },
                            },
                            kind,
                        ));
                    }

                    // Some paths exit (`return` / `break`) and others fall
                    // through: bare value arms are still refused, while
                    // fallthrough paths continue into the rest of the block.
                    for (index, (_, _, kind, arm_span)) in arms.iter().enumerate() {
                        if *kind == ArmKind::Value {
                            let message = if index == 0 {
                                "this `if` gives a value on some paths only; write `return ...;` (or `break ...;` in a loop) to exit early, or end the statement with `;`"
                            } else {
                                "an `else if` after an `if` of statements is statements too: end what it gives with `;`, or `return` / `break` it"
                            };
                            return Err(ParseError {
                                span: *arm_span,
                                message: message.to_owned(),
                            });
                        }
                    }
                    if let Some((_, ArmKind::Value, else_span)) = &else_arm {
                        return Err(ParseError {
                            span: *else_span,
                            message: "the `else` of an `if` of statements is statements too: end what it gives with `;`, or `return` / `break` it".to_owned(),
                        });
                    }
                    let otherwise = else_arm.map_or_else(
                        || Block {
                            lets: Vec::new(),
                            result: Self::fall(span),
                        },
                        |(block, ..)| block,
                    );
                    let branch_expr = Self::fold_ifs(arms, otherwise);
                    let (after, after_kind) = self.block_body_with(effects)?;
                    if after.lets.is_empty() && matches!(after.result.kind, ExprKind::Fall) {
                        return Ok((
                            Block {
                                lets,
                                result: branch_expr,
                            },
                            ArmKind::Partial,
                        ));
                    }
                    let combined_kind = match after_kind {
                        ArmKind::Fall | ArmKind::Partial => ArmKind::Partial,
                        ArmKind::Exit => ArmKind::Exit,
                        ArmKind::Value => ArmKind::Value,
                    };
                    return Ok((
                        Block {
                            lets,
                            result: Expr {
                                kind: ExprKind::Guard {
                                    branch: Box::new(Block {
                                        lets: Vec::new(),
                                        result: branch_expr,
                                    }),
                                    after: Box::new(after),
                                },
                                span,
                            },
                        },
                        combined_kind,
                    ));
                }
            }
            // Statement-level `loop count [until cond] { ... }` (without `with`).
            if self.is_keyword("loop") {
                let saved = self.position;
                let span = self.span();
                self.next();
                let count = self.expr()?;
                if self.is_keyword("with") {
                    self.position = saved;
                } else {
                    if let ExprKind::Int(literal) = &count.kind
                        && *literal <= 0
                    {
                        return Err(ParseError {
                            span: count.span,
                            message: format!(
                                "`loop` needs a positive integer bound, found {literal}"
                            ),
                        });
                    }
                    let until = if self.is_keyword("until") {
                        self.next();
                        Some(Box::new(self.expr()?))
                    } else {
                        None
                    };
                    let (body, body_kind) = self.effects_block()?;
                    if body_kind == ArmKind::Value {
                        return Err(ParseError {
                            span,
                            message: "a statement `loop count { ... }` mutates `var` bindings (end statements with `;`); to yield a value, write `loop count with acc = init { next }`".into(),
                        });
                    }
                    lets.push((
                        Spanned {
                            value: "_".to_owned(),
                            span,
                        },
                        Expr {
                            kind: ExprKind::StmtLoop {
                                count: Box::new(count),
                                until,
                                body: Box::new(body),
                            },
                            span,
                        },
                    ));
                    continue;
                }
            }
            // Statement-level `match` whose arms are statements (ending in `;` / `{}`) or early exits.
            if self.is_keyword("match") {
                let saved = self.position;
                let span = self.span();
                self.next();
                let scrutinee = self.expr()?;
                self.expect_punct("{")?;
                let mut arms = Vec::new();
                let mut arm_kinds = Vec::new();
                let mut otherwise_arm: Option<(Block, ArmKind, Span)> = None;
                let mut parsed_ok = true;
                while !self.is_punct("}") {
                    if self.is_keyword("_") {
                        let uspan = self.span();
                        self.next();
                        self.expect_punct("=>")?;
                        let (body, kind) = self.effects_arm_body()?;
                        self.eat_punct(",");
                        otherwise_arm = Some((body, kind, uspan));
                        break;
                    }
                    let arm_span = self.span();
                    let (values, variants, bindings) = self.match_arm_pattern()?;
                    self.expect_punct("=>")?;
                    let (body, kind) = self.effects_arm_body()?;
                    arms.push(MatchArm {
                        values,
                        variants,
                        bindings,
                        body,
                    });
                    arm_kinds.push((kind, arm_span));
                    if !self.eat_punct(",") && !self.is_punct("}") {
                        parsed_ok = false;
                        break;
                    }
                }
                let has_fall = parsed_ok
                    && (arm_kinds
                        .iter()
                        .any(|(k, _)| matches!(k, ArmKind::Fall | ArmKind::Partial))
                        || otherwise_arm
                            .as_ref()
                            .is_some_and(|(_, k, _)| matches!(k, ArmKind::Fall | ArmKind::Partial)));
                if !has_fall {
                    self.position = saved;
                } else {
                    self.expect_punct("}")?;
                    for (kind, arm_span) in &arm_kinds {
                        if *kind == ArmKind::Value {
                            return Err(ParseError {
                                span: *arm_span,
                                message: "this `match` arm gives a bare value beside statement arms; end it with `;`, or exit with `return` / `break`".into(),
                            });
                        }
                    }
                    if let Some((_, ArmKind::Value, uspan)) = &otherwise_arm {
                        return Err(ParseError {
                            span: *uspan,
                            message: "this `_` arm gives a bare value beside statement arms; end it with `;`, or exit with `return` / `break`".into(),
                        });
                    }
                    let all_fall = arm_kinds.iter().all(|(k, _)| *k == ArmKind::Fall)
                        && otherwise_arm
                            .as_ref()
                            .is_none_or(|(_, k, _)| *k == ArmKind::Fall);
                    let otherwise = match otherwise_arm {
                        Some((block, ..)) => Some(Box::new(block)),
                        None if arms.iter().all(|arm| arm.values.is_empty()) => None,
                        None => Some(Box::new(Block {
                            lets: Vec::new(),
                            result: Self::fall(span),
                        })),
                    };
                    let match_expr = Expr {
                        kind: ExprKind::Match {
                            scrutinee: Box::new(scrutinee),
                            arms,
                            otherwise,
                        },
                        span,
                    };
                    if all_fall {
                        lets.push((
                            Spanned {
                                value: "_".to_owned(),
                                span,
                            },
                            match_expr,
                        ));
                        continue;
                    }
                    let (after, after_kind) = self.block_body_with(effects)?;
                    if after.lets.is_empty() && matches!(after.result.kind, ExprKind::Fall) {
                        return Ok((
                            Block {
                                lets,
                                result: match_expr,
                            },
                            ArmKind::Partial,
                        ));
                    }
                    let combined_kind = match after_kind {
                        ArmKind::Fall | ArmKind::Partial => ArmKind::Partial,
                        ArmKind::Exit => ArmKind::Exit,
                        ArmKind::Value => ArmKind::Value,
                    };
                    return Ok((
                        Block {
                            lets,
                            result: Expr {
                                kind: ExprKind::Guard {
                                    branch: Box::new(Block {
                                        lets: Vec::new(),
                                        result: match_expr,
                                    }),
                                    after: Box::new(after),
                                },
                                span,
                            },
                        },
                        combined_kind,
                    ));
                }
            }
            // Contextual `var name [: Type] = expr;` / `var (a, b) = expr;` / `var { x, y } = expr;`.
            // `var` remains unreserved so existing `let var = ...;` continues to parse identically.
            if self.is_keyword("var")
                && matches!(
                    self.tokens.get(self.position + 1).map(|l| &l.token),
                    Some(Token::Ident(_) | Token::Punct("{") | Token::Punct("("))
                )
            {
                self.next();
                if self.is_punct("{") {
                    self.destructure(&mut lets, true)?;
                } else if self.is_punct("(") {
                    self.destructure_tuple(&mut lets, true)?;
                } else {
                    let name = self.ident("a variable name")?;
                    let ty = if self.eat_punct(":") {
                        Some(self.type_name()?)
                    } else {
                        None
                    };
                    self.expect_punct("=")?;
                    let value = self.expr()?;
                    self.expect_punct(";")?;
                    let span = name.span;
                    lets.push((
                        Spanned {
                            value: "_".to_owned(),
                            span,
                        },
                        Expr {
                            kind: ExprKind::VarDecl {
                                name,
                                ty,
                                value: Box::new(value),
                            },
                            span,
                        },
                    ));
                }
            } else if self.is_keyword("let") {
                self.next();
                if self.is_keyword("mut")
                    && matches!(
                        self.tokens.get(self.position + 1).map(|l| &l.token),
                        Some(Token::Ident(_) | Token::Punct("{") | Token::Punct("("))
                    )
                {
                    return Err(self.error(
                        "mutable bindings use `var name = value;` (there is no `let mut`)",
                    ));
                }
                if self.is_punct("{") {
                    self.destructure(&mut lets, false)?;
                } else if self.is_punct("(") {
                    self.destructure_tuple(&mut lets, false)?;
                } else {
                    let name = self.ident("a binding name")?;
                    let ty = if self.eat_punct(":") {
                        Some(self.type_name()?)
                    } else {
                        None
                    };
                    self.expect_punct("=")?;
                    let mut value = self.expr()?;
                    self.expect_punct(";")?;
                    if let Some(ty) = ty {
                        let span = value.span;
                        value = Expr {
                            kind: ExprKind::Typed(Box::new(value), ty),
                            span,
                        };
                    }
                    lets.push((name, value));
                }
            } else if self.is_keyword("return") {
                self.next();
                let result = self.expr()?;
                self.expect_punct(";")?;
                self.expect_punct("}")?;
                return Ok((Block { lets, result }, ArmKind::Exit));
            } else if self.is_keyword("break") {
                // `break expr;` ends an expression loop; `break;` ends a statement loop.
                let span = self.span();
                self.next();
                let value = if self.eat_punct(";") {
                    None
                } else {
                    let expr = self.expr()?;
                    self.expect_punct(";")?;
                    Some(Box::new(expr))
                };
                self.expect_punct("}")?;
                return Ok((
                    Block {
                        lets,
                        result: Expr {
                            kind: ExprKind::Break(value),
                            span,
                        },
                    },
                    ArmKind::Exit,
                ));
            } else if self.is_punct("}") {
                if effects {
                    let span = self.span();
                    self.next();
                    return Ok((
                        Block {
                            lets,
                            result: Self::fall(span),
                        },
                        ArmKind::Fall,
                    ));
                }
                return Err(self.error("a block must end with `return expr;` or a value"));
            } else {
                let stmt_start = self.position;
                let stmt_word = match self.peek() {
                    Token::Ident(word) => Some(word.clone()),
                    _ => None,
                };
                let stmt_span = self.span();
                let result = match self.expr() {
                    Ok(expr) => expr,
                    Err(err) => {
                        if let Some(hint) = Self::foreign_stmt_hint(stmt_word.as_deref(), stmt_span)
                        {
                            return Err(hint);
                        }
                        return Err(err);
                    }
                };
                // Assignment statement: `target = expr;` or `target op= expr;`.
                let assign_op = match self.peek() {
                    Token::Punct("=") => Some(None),
                    Token::Punct("+=") => Some(Some(BinaryOp::Add)),
                    Token::Punct("-=") => Some(Some(BinaryOp::Sub)),
                    Token::Punct("*=") => Some(Some(BinaryOp::Mul)),
                    Token::Punct("/=") => Some(Some(BinaryOp::Div)),
                    _ => None,
                };
                if let Some(op) = assign_op {
                    let op_span = self.span();
                    self.next();
                    let target = expr_to_assign_target(result)?;
                    let value = self.expr()?;
                    self.expect_punct(";")?;
                    lets.push((
                        Spanned {
                            value: "_".to_owned(),
                            span: op_span,
                        },
                        Expr {
                            kind: ExprKind::Assign {
                                target,
                                op,
                                value: Box::new(value),
                            },
                            span: op_span,
                        },
                    ));
                    continue;
                }
                // An expression followed by `;` is a statement for its effect
                // (a `put`), bound to `_`; without one it is the block's value.
                if self.eat_punct(";") {
                    let span = result.span;
                    lets.push((
                        Spanned {
                            value: "_".to_owned(),
                            span,
                        },
                        result,
                    ));
                    continue;
                }
                if !self.is_punct("}")
                    && let Some(hint) = Self::foreign_stmt_hint(stmt_word.as_deref(), stmt_span)
                    && stmt_start < self.position
                {
                    return Err(hint);
                }
                self.expect_punct("}")?;
                return Ok((Block { lets, result }, ArmKind::Value));
            }
        }
    }

    /// Targeted diagnostic when a statement fails to parse after starting with
    /// an unfamiliar keyword from C/GLSL/Rust/JS (`for`, `while`, `const`).
    /// Never called on valid expressions, so these words remain unreserved.
    fn foreign_stmt_hint(word: Option<&str>, span: Span) -> Option<ParseError> {
        let message = match word? {
            "for" | "while" => {
                "Entelechy uses bounded `loop count { ... }` or `loop count with acc = init [until cond] { next }` instead of `for`/`while` (read the iteration index with `index()`, exit early with `break;` / `break val;`)"
            }
            "const" => {
                "Entelechy has no `const`; use `let name = value;` inside a block or a zero-argument `fn name() -> Type { return value; }` at top level"
            }
            _ => return None,
        };
        Some(ParseError {
            span,
            message: message.to_owned(),
        })
    }

    /// The fallthrough leaf of a statement-level `if` arm.
    fn fall(span: Span) -> Expr {
        Expr {
            kind: ExprKind::Fall,
            span,
        }
    }

    /// Folds an `if` / `else if` chain right-to-left over its final `otherwise`
    /// block without recursing in the parser.
    fn fold_ifs(mut arms: Vec<(Expr, Block, ArmKind, Span)>, mut otherwise: Block) -> Expr {
        let (first_cond, first_then, _, first_span) = arms.remove(0);
        for (condition, then, _, span) in arms.into_iter().rev() {
            let expr = Expr {
                kind: ExprKind::If {
                    condition: Box::new(condition),
                    then: Box::new(then),
                    otherwise: Box::new(otherwise),
                },
                span,
            };
            otherwise = Block {
                lets: Vec::new(),
                result: expr,
            };
        }
        Expr {
            kind: ExprKind::If {
                condition: Box::new(first_cond),
                then: Box::new(first_then),
                otherwise: Box::new(otherwise),
            },
            span: first_span,
        }
    }

    /// An arm of a statement-level `if` or `loop`: a block that may be statements alone
    /// or may exit early on some or all paths.
    fn effects_block(&mut self) -> Result<(Block, ArmKind), ParseError> {
        if self.at_record() {
            return Ok((self.block()?, ArmKind::Value));
        }
        self.expect_punct("{")?;
        self.block_body_with(true)
    }

    /// An arm body inside a potentially statement-level `match`.
    fn effects_arm_body(&mut self) -> Result<(Block, ArmKind), ParseError> {
        if self.is_punct("{") {
            self.effects_block()
        } else {
            Ok((
                Block {
                    lets: Vec::new(),
                    result: self.expr()?,
                },
                ArmKind::Value,
            ))
        }
    }

    fn expr(&mut self) -> Result<Expr, ParseError> {
        self.or()
    }

    fn or(&mut self) -> Result<Expr, ParseError> {
        self.nested(Self::or_level)
    }

    fn or_level(&mut self) -> Result<Expr, ParseError> {
        let mut left = self.and()?;
        while self.is_punct("||") {
            self.next();
            let right = self.and()?;
            left = self.binary(BinaryOp::Or, left, right)?;
        }
        Ok(left)
    }

    fn and(&mut self) -> Result<Expr, ParseError> {
        self.nested(Self::and_level)
    }

    fn and_level(&mut self) -> Result<Expr, ParseError> {
        let mut left = self.comparison()?;
        while self.is_punct("&&") {
            self.next();
            let right = self.comparison()?;
            left = self.binary(BinaryOp::And, left, right)?;
        }
        Ok(left)
    }

    fn comparison(&mut self) -> Result<Expr, ParseError> {
        self.nested(Self::comparison_level)
    }

    fn comparison_level(&mut self) -> Result<Expr, ParseError> {
        let left = self.bit_or()?;
        let op = match self.peek() {
            Token::Punct("<") => BinaryOp::Less,
            Token::Punct("<=") => BinaryOp::LessEqual,
            Token::Punct(">") => BinaryOp::Greater,
            Token::Punct(">=") => BinaryOp::GreaterEqual,
            Token::Punct("==") => BinaryOp::Equal,
            Token::Punct("!=") => BinaryOp::NotEqual,
            _ => return Ok(left),
        };
        self.next();
        let right = self.bit_or()?;
        let result = self.binary(op, left, right)?;
        if matches!(
            self.peek(),
            Token::Punct("<" | "<=" | ">" | ">=" | "==" | "!=")
        ) {
            return Err(self.error("comparisons do not chain; parenthesize or use `&&`"));
        }
        Ok(result)
    }

    /// The integer bit operators bind between comparison and arithmetic,
    /// loosest first: `|`, then `^`, then `&`, then the shifts.
    fn bit_or(&mut self) -> Result<Expr, ParseError> {
        self.nested(Self::bit_or_level)
    }

    fn bit_or_level(&mut self) -> Result<Expr, ParseError> {
        let mut left = self.bit_xor()?;
        while self.is_punct("|") {
            self.next();
            let right = self.bit_xor()?;
            left = self.binary(BinaryOp::BitOr, left, right)?;
        }
        Ok(left)
    }

    fn bit_xor(&mut self) -> Result<Expr, ParseError> {
        self.nested(Self::bit_xor_level)
    }

    fn bit_xor_level(&mut self) -> Result<Expr, ParseError> {
        let mut left = self.bit_and()?;
        while self.is_punct("^") {
            self.next();
            let right = self.bit_and()?;
            left = self.binary(BinaryOp::BitXor, left, right)?;
        }
        Ok(left)
    }

    fn bit_and(&mut self) -> Result<Expr, ParseError> {
        self.nested(Self::bit_and_level)
    }

    fn bit_and_level(&mut self) -> Result<Expr, ParseError> {
        let mut left = self.shift()?;
        while self.is_punct("&") {
            self.next();
            let right = self.shift()?;
            left = self.binary(BinaryOp::BitAnd, left, right)?;
        }
        Ok(left)
    }

    fn shift(&mut self) -> Result<Expr, ParseError> {
        self.nested(Self::shift_level)
    }

    fn shift_level(&mut self) -> Result<Expr, ParseError> {
        let mut left = self.additive()?;
        loop {
            let op = if self.is_punct("<<") {
                BinaryOp::Shl
            } else if self.is_punct(">>>") {
                BinaryOp::Ushr
            } else if self.is_punct(">>") {
                BinaryOp::Shr
            } else {
                return Ok(left);
            };
            self.next();
            let right = self.additive()?;
            left = self.binary(op, left, right)?;
        }
    }

    fn additive(&mut self) -> Result<Expr, ParseError> {
        self.nested(Self::additive_level)
    }

    fn additive_level(&mut self) -> Result<Expr, ParseError> {
        let mut left = self.multiplicative()?;
        loop {
            let op = if self.is_punct("+") {
                BinaryOp::Add
            } else if self.is_punct("-") {
                BinaryOp::Sub
            } else {
                return Ok(left);
            };
            self.next();
            let right = self.multiplicative()?;
            left = self.binary(op, left, right)?;
        }
    }

    fn multiplicative(&mut self) -> Result<Expr, ParseError> {
        self.nested(Self::multiplicative_level)
    }

    fn multiplicative_level(&mut self) -> Result<Expr, ParseError> {
        let mut left = self.unary()?;
        loop {
            let op = if self.is_punct("*") {
                BinaryOp::Mul
            } else if self.is_punct("/") {
                BinaryOp::Div
            } else if self.is_punct("%") {
                BinaryOp::Rem
            } else {
                return Ok(left);
            };
            self.next();
            let right = self.unary()?;
            left = self.binary(op, left, right)?;
        }
    }

    fn unary(&mut self) -> Result<Expr, ParseError> {
        self.nested(|parser| {
            parser.deeper()?;
            parser.unary_level()
        })
    }

    fn unary_level(&mut self) -> Result<Expr, ParseError> {
        if self.is_punct("-") {
            let span = self.next().1;
            let inner = self.unary()?;
            return Ok(Expr {
                kind: ExprKind::Neg(Box::new(inner)),
                span,
            });
        }
        if self.is_punct("!") {
            let span = self.next().1;
            let inner = self.unary()?;
            return Ok(Expr {
                kind: ExprKind::Not(Box::new(inner)),
                span,
            });
        }
        self.postfix()
    }

    fn postfix(&mut self) -> Result<Expr, ParseError> {
        let mut expr = self.primary()?;
        loop {
            if self.eat_punct(".") {
                let member = match self.peek() {
                    &Token::Int(k) if k >= 0 => {
                        let (_, span) = self.next();
                        Spanned {
                            value: k.to_string(),
                            span,
                        }
                    }
                    _ => self.ident("a component name")?,
                };
                // Enum variant constructor with payload:
                // `Hit.Circle(r)` or `Hit.Node { id: 1, dist: 0.5 }`.
                let is_enum_variant = matches!(
                    &expr.kind,
                    ExprKind::Name(enum_name)
                        if enum_name
                            .rsplit("::")
                            .next()
                            .is_some_and(|plain| plain.starts_with(|c: char| c.is_ascii_uppercase()))
                ) && member
                    .value
                    .starts_with(|c: char| c.is_ascii_uppercase());
                if is_enum_variant && self.eat_punct("(") {
                    let ExprKind::Name(enum_name) = expr.kind else {
                        unreachable!()
                    };
                    let mut args = Vec::new();
                    while !self.is_punct(")") {
                        args.push(self.expr()?);
                        if !self.eat_punct(",") {
                            break;
                        }
                    }
                    self.expect_punct(")")?;
                    expr = Expr {
                        span: expr.span,
                        kind: ExprKind::VariantTuple {
                            enum_name: Spanned {
                                value: enum_name,
                                span: expr.span,
                            },
                            variant: member,
                            args,
                        },
                    };
                } else if is_enum_variant && self.at_record() {
                    let ExprKind::Name(enum_name) = expr.kind else {
                        unreachable!()
                    };
                    self.expect_punct("{")?;
                    let mut fields = Vec::new();
                    while !self.is_punct("}") {
                        let field = self.ident("a field name")?;
                        self.expect_punct(":")?;
                        let value = self.expr()?;
                        fields.push((field, value));
                        if !self.eat_punct(",") && !self.eat_punct(";") {
                            break;
                        }
                    }
                    self.expect_punct("}")?;
                    expr = Expr {
                        span: expr.span,
                        kind: ExprKind::VariantStruct {
                            enum_name: Spanned {
                                value: enum_name,
                                span: expr.span,
                            },
                            variant: member,
                            fields,
                        },
                    };
                } else {
                    expr = Expr {
                        span: expr.span,
                        kind: ExprKind::Member(Box::new(expr), member.value),
                    };
                }
            } else if self.eat_punct("[") {
                let index = self.expr()?;
                self.expect_punct("]")?;
                expr = Expr {
                    span: expr.span,
                    kind: ExprKind::Subscript(Box::new(expr), Box::new(index)),
                };
            } else {
                return Ok(expr);
            }
        }
    }

    fn primary(&mut self) -> Result<Expr, ParseError> {
        let span = self.span();
        match self.peek().clone() {
            Token::Float(value) => {
                self.next();
                Ok(Expr {
                    kind: ExprKind::Float(value),
                    span,
                })
            }
            Token::Int(value) => {
                self.next();
                Ok(Expr {
                    kind: ExprKind::Int(value),
                    span,
                })
            }
            Token::Double(value) => {
                self.next();
                Ok(Expr {
                    kind: ExprKind::Double(value),
                    span,
                })
            }
            Token::Long(value) => {
                self.next();
                Ok(Expr {
                    kind: ExprKind::Long(value),
                    span,
                })
            }
            Token::Ident(name) if name == "true" || name == "false" => {
                self.next();
                Ok(Expr {
                    kind: ExprKind::Bool(name == "true"),
                    span,
                })
            }
            Token::Ident(name) if name == "if" => {
                let (condition, then) = match self.read_ifs.remove(&self.position) {
                    Some((condition, then, at_else)) => {
                        self.position = at_else;
                        (condition, then)
                    }
                    None => {
                        self.next();
                        let condition = self.expr()?;
                        let then = self.block()?;
                        (condition, then)
                    }
                };
                self.keyword("else")?;
                let otherwise = if self.is_keyword("if") {
                    let nested = self.primary()?;
                    Block {
                        lets: Vec::new(),
                        result: nested,
                    }
                } else {
                    self.block()?
                };
                Ok(Expr {
                    kind: ExprKind::If {
                        condition: Box::new(condition),
                        then: Box::new(then),
                        otherwise: Box::new(otherwise),
                    },
                    span,
                })
            }
            Token::Ident(name) if name == "match" => {
                self.next();
                let scrutinee = self.expr()?;
                self.expect_punct("{")?;
                let mut arms = Vec::new();
                let otherwise = loop {
                    if self.is_keyword("_") {
                        self.next();
                        self.expect_punct("=>")?;
                        let body = self.arm_body()?;
                        self.eat_punct(",");
                        self.expect_punct("}")?;
                        break Some(Box::new(body));
                    }
                    let (values, variants, bindings) = self.match_arm_pattern()?;
                    self.expect_punct("=>")?;
                    let body = self.arm_body()?;
                    arms.push(MatchArm {
                        values,
                        variants,
                        bindings,
                        body,
                    });
                    if !self.eat_punct(",") && !self.is_punct("}") {
                        return Err(self.unexpected("`,` between `match` arms"));
                    }
                    if self.is_punct("}") {
                        // Arms naming only variants may name them all.
                        if arms.iter().all(|arm| arm.values.is_empty()) {
                            self.next();
                            break None;
                        }
                        return Err(self.error(
                            "a `match` ends with a `_ => ...` arm, unless its arms name an enum's variants",
                        ));
                    }
                };
                Ok(Expr {
                    kind: ExprKind::Match {
                        scrutinee: Box::new(scrutinee),
                        arms,
                        otherwise,
                    },
                    span,
                })
            }
            Token::Ident(name) if name == "loop" => {
                self.next();
                let count = self.expr()?;
                if let ExprKind::Int(literal) = &count.kind
                    && *literal <= 0
                {
                    return Err(ParseError {
                        span: count.span,
                        message: format!("`loop` needs a positive integer bound, found {literal}"),
                    });
                }
                self.keyword("with")?;
                let (name, init, more) = if self.eat_punct("(") {
                    let first_name = self.ident("a carried value name")?;
                    self.expect_punct("=")?;
                    let first_init = self.expr()?;
                    let mut more = Vec::new();
                    while self.eat_punct(",") {
                        if self.is_punct(")") {
                            break;
                        }
                        let next_name = self.ident("a carried value name")?;
                        self.expect_punct("=")?;
                        let next_init = self.expr()?;
                        more.push((next_name, next_init));
                    }
                    self.expect_punct(")")?;
                    (first_name, first_init, more)
                } else {
                    let name = self.ident("a carried value name")?;
                    self.expect_punct("=")?;
                    let init = self.expr()?;
                    (name, init, Vec::new())
                };
                let until = if self.is_keyword("until") {
                    self.next();
                    Some(Box::new(self.expr()?))
                } else {
                    None
                };
                let body = self.block()?;
                Ok(Expr {
                    kind: ExprKind::Loop {
                        count: Box::new(count),
                        name,
                        init: Box::new(init),
                        more,
                        until,
                        body: Box::new(body),
                    },
                    span,
                })
            }
            Token::Ident(name) if RESERVED.contains(&name.as_str()) => {
                Err(self.unexpected("an expression"))
            }
            // A struct built (`Ray { .. }`, `Pair<Int, Float> { .. }`) or a generic
            // enum prefix (`Option<Float>.Some(x)` / `Option<Float>.None`).
            Token::Ident(name)
                if name
                    .rsplit("::")
                    .next()
                    .is_some_and(|plain| plain.starts_with(|c: char| c.is_ascii_uppercase()))
                    && (self.at_struct_literal_at(self.position + 1)
                        || matches!(
                            self.tokens.get(self.position + 1).map(|l| &l.token),
                            Some(Token::Punct("<"))
                        )) =>
            {
                let saved_pos = self.position;
                let saved_gt = self.pending_gt;
                let (_, span) = self.next();
                if self.eat_punct("<") {
                    if let Ok(args) = self.generic_type_args()
                        && (self.at_struct_literal_at(self.position) || self.is_punct("."))
                    {
                        let full = format!("{name}<{}>", args.join(", "));
                        if self.at_struct_literal_at(self.position) {
                            return self.struct_literal(Spanned { value: full, span });
                        }
                        return Ok(Expr {
                            kind: ExprKind::Name(full),
                            span,
                        });
                    }
                    // Not a generic struct or enum prefix (e.g. `MAX < x`): backtrack cleanly.
                    self.position = saved_pos;
                    self.pending_gt = saved_gt;
                    let (_, span) = self.next();
                    Ok(Expr {
                        kind: ExprKind::Name(name),
                        span,
                    })
                } else {
                    self.struct_literal(Spanned { value: name, span })
                }
            }
            // Non-escaping compile-time lambda: `|x| expr`, `|x: Float, y| { ... }`, `|| expr`.
            Token::Punct("|") | Token::Punct("||") => {
                let empty = self.is_punct("||");
                self.next();
                let mut params = Vec::new();
                if !empty {
                    while !self.is_punct("|") {
                        let pname = self.ident("a lambda parameter name")?;
                        let pty = if self.eat_punct(":") {
                            Some(self.type_name()?)
                        } else {
                            None
                        };
                        params.push((pname, pty));
                        if !self.eat_punct(",") {
                            break;
                        }
                    }
                    self.expect_punct("|")?;
                }
                let body = if self.is_punct("{") && !self.at_record() {
                    self.block()?
                } else {
                    Block {
                        lets: Vec::new(),
                        result: self.expr()?,
                    }
                };
                Ok(Expr {
                    kind: ExprKind::Lambda {
                        params,
                        body: Box::new(body),
                    },
                    span,
                })
            }
            Token::Ident(name) => {
                self.next();
                if self.eat_punct("(") {
                    let mut args = Vec::new();
                    while !self.is_punct(")") {
                        args.push(self.expr()?);
                        if !self.eat_punct(",") {
                            break;
                        }
                    }
                    self.expect_punct(")")?;
                    Ok(Expr {
                        kind: ExprKind::Call(name, args),
                        span,
                    })
                } else {
                    Ok(Expr {
                        kind: ExprKind::Name(name),
                        span,
                    })
                }
            }
            Token::Punct("{") if self.at_record() => self.record_literal(),
            Token::Punct("(") => {
                self.next();
                let first = self.expr()?;
                if self.eat_punct(",") {
                    let mut items = vec![first];
                    while !self.is_punct(")") {
                        items.push(self.expr()?);
                        if !self.eat_punct(",") {
                            break;
                        }
                    }
                    self.expect_punct(")")?;
                    if items.len() < 2 {
                        return Err(ParseError {
                            span,
                            message: "a tuple has at least two elements, `(a, b)`".into(),
                        });
                    }
                    Ok(Expr {
                        kind: ExprKind::Tuple(items),
                        span,
                    })
                } else {
                    self.expect_punct(")")?;
                    Ok(first)
                }
            }
            Token::Punct("[") => {
                self.next();
                if self.is_punct("]") {
                    return Err(self.error("an array literal has at least one element"));
                }
                let is_each = self.is_keyword("each")
                    && (matches!(
                        self.tokens.get(self.position + 1).map(|l| &l.token),
                        Some(Token::Int(_))
                    ) || (matches!(
                        self.tokens.get(self.position + 1).map(|l| &l.token),
                        Some(Token::Ident(w)) if !RESERVED.contains(&w.as_str())
                    ) && matches!(
                        self.tokens.get(self.position + 2).map(|l| &l.token),
                        Some(Token::Punct("{"))
                    )));
                if is_each {
                    self.next();
                    let count = match self.next() {
                        (Token::Int(count), count_span) if count > 0 => Spanned {
                            value: crate::ArrayCount::Literal(count as u32),
                            span: count_span,
                        },
                        (Token::Ident(name), count_span) if !RESERVED.contains(&name.as_str()) => {
                            Spanned {
                                value: crate::ArrayCount::Const(name),
                                span: count_span,
                            }
                        }
                        (token, count_span) => {
                            return Err(ParseError {
                                span: count_span,
                                message: format!(
                                    "`[each count {{ ... }}]` needs a positive integer count or `const` parameter, found {}",
                                    token.describe()
                                ),
                            });
                        }
                    };
                    let body = self.block()?;
                    self.expect_punct("]")?;
                    return Ok(Expr {
                        kind: ExprKind::Each(count, Box::new(body)),
                        span,
                    });
                }
                let first = self.expr()?;
                if self.eat_punct(";") {
                    let count = match self.next() {
                        (Token::Int(count), count_span) if count > 0 => Spanned {
                            value: crate::ArrayCount::Literal(count as u32),
                            span: count_span,
                        },
                        (Token::Ident(name), count_span) if !RESERVED.contains(&name.as_str()) => {
                            Spanned {
                                value: crate::ArrayCount::Const(name),
                                span: count_span,
                            }
                        }
                        (token, count_span) => {
                            return Err(ParseError {
                                span: count_span,
                                message: format!(
                                    "`[value; count]` needs a positive integer count or `const` parameter, found {}",
                                    token.describe()
                                ),
                            });
                        }
                    };
                    self.expect_punct("]")?;
                    return Ok(Expr {
                        kind: ExprKind::Repeat(Box::new(first), count),
                        span,
                    });
                }
                let mut elements = vec![first];
                while self.eat_punct(",") {
                    if self.is_punct("]") {
                        break;
                    }
                    elements.push(self.expr()?);
                }
                self.expect_punct("]")?;
                Ok(Expr {
                    kind: ExprKind::Array(elements),
                    span,
                })
            }
            _ => Err(self.unexpected("an expression")),
        }
    }
}

/// What a Kernel's body holds, each item begun by its word; `domain`
/// only in a Kernel written in place.
const KERNEL_ITEMS: [&str; 16] = [
    "requires", "budget", "domain", "input", "param", "output", "memory", "struct", "type", "fn",
    "compute", "scan", "scatter", "prefix", "group", "merge",
];

/// The words the language keeps for itself: each begins a statement or an
/// expression, or goes between the parts of one, so no name may be one.
/// The words that begin a document's or a Kernel's items (`kernel`,
/// `input`, `type`, `from` and the rest) begin nothing where a name stands,
/// so a name may be any of them.
pub const RESERVED: [&str; 9] = [
    "let", "return", "if", "else", "match", "loop", "with", "until", "break",
];

fn binary(op: BinaryOp, left: Expr, right: Expr) -> Expr {
    Expr {
        span: left.span,
        kind: ExprKind::Binary(op, Box::new(left), Box::new(right)),
    }
}

fn expr_to_assign_target(expr: Expr) -> Result<AssignTarget, ParseError> {
    let mut steps = Vec::new();
    let mut cur = expr;
    loop {
        match cur.kind {
            ExprKind::Name(name) => {
                steps.reverse();
                return Ok(AssignTarget {
                    root: Spanned {
                        value: name,
                        span: cur.span,
                    },
                    steps,
                });
            }
            ExprKind::Member(inner, field) => {
                steps.push(AssignStep::Field(Spanned {
                    value: field,
                    span: cur.span,
                }));
                cur = *inner;
            }
            ExprKind::Subscript(inner, index) => {
                steps.push(AssignStep::Index(*index));
                cur = *inner;
            }
            _ => {
                return Err(ParseError {
                    span: cur.span,
                    message:
                        "cannot assign to this expression; assign to a `var` binding, field, or index"
                            .into(),
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A name qualified by a package is one name where a name is used
    /// (called, built, named as a type); a name declared or bound is a
    /// plain word; a name is qualified once; `::` stands between two words.
    #[test]
    fn a_name_qualified_by_its_package_is_one_name_where_it_is_used() {
        let document = parse_document(
            "fn f(m: [ui_panel::Mark; 2]) -> ui_panel::Mark { return random::fbm2(ui_panel::Mark { b: m[0].b }); }",
        )
        .unwrap();
        let f = &document.functions[0];
        assert_eq!(f.args[0].1.value, "[ui_panel::Mark; 2]");
        assert_eq!(f.ret.value, "ui_panel::Mark");
        let ExprKind::Call(name, args) = &f.body.result.kind else {
            panic!("{:?}", f.body.result);
        };
        assert_eq!(name, "random::fbm2");
        assert!(
            matches!(&args[0].kind, ExprKind::Struct { name, .. } if name.value == "ui_panel::Mark")
        );
        for (text, says) in [
            (
                "fn random::fbm2() -> Int { return 1; }",
                "a plain word, `fbm2`",
            ),
            (
                "fn f() -> Int { let a::b = 1; return 1; }",
                "a plain word, `b`",
            ),
            (
                "fn f() -> Int { return a::b::c(); }",
                "qualifies a name once",
            ),
            (
                "fn f() -> Int { return a :: b(); }",
                "`::` joins a package's name",
            ),
        ] {
            let error = parse_document(text).unwrap_err();
            assert!(error.message.contains(says), "{text}: {error}");
        }
    }

    /// A word a Kernel's body does not begin an item with is refused with
    /// every word it does, and each of those is taken as one.
    #[test]
    fn a_kernel_item_the_body_lacks_is_refused_naming_every_one_it_takes() {
        let inline = "node n: kernel { zzq <- a.result; compute { return 1; } }\n";
        let error = parse_document(inline).unwrap_err();
        for item in KERNEL_ITEMS {
            assert!(error.message.contains(&format!("`{item}`")), "{error}");
        }
        assert!(
            error.message.contains("input zzq: T <- node.port;"),
            "{error}"
        );
        let library = parse_document("kernel t.k@1 { zzq; compute { return 1; } }").unwrap_err();
        assert!(!library.message.contains("`domain`"), "{library}");
        assert!(!library.message.contains("wires an input"), "{library}");
        for item in KERNEL_ITEMS {
            let body = format!("node n: kernel {{ {item} }}\n");
            let taken = parse_document(&body).unwrap_err();
            assert!(
                !taken.message.contains("expected one of"),
                "`{item}` is not taken as an item: {taken}"
            );
        }
    }

    /// A node's own member written inside a Kernel written in place is
    /// refused saying where it belongs: on a node placing a named Kernel.
    #[test]
    fn a_nodes_member_inside_a_kernel_written_in_place_says_where_it_belongs() {
        for member in ["times = 3;", "carry s <- result;", "async = true;"] {
            let inline = format!("node n: kernel {{ {member} compute {{ return 1; }} }}\n");
            let error = parse_document(&inline).unwrap_err();
            assert!(
                error
                    .message
                    .contains("belongs to a node placing a named Kernel"),
                "{member}: {error}"
            );
        }
        let library =
            parse_document("kernel t.k@1 { times = 3; compute { return 1; } }").unwrap_err();
        assert!(!library.message.contains("belongs to a node"), "{library}");
    }

    /// The words that begin items name things anywhere else: a node, a port,
    /// a binding, a function, its arguments and a struct's fields.
    #[test]
    fn the_words_that_begin_items_name_things_anywhere_else() {
        let document = "struct Edge { from: Int; type: Int; }
            fn merge(input: Int, output: Int) -> Int { return input + output; }
            node from: kernel {
                requires { field.read; field.write; }
                input graph: Rows<Int> <~ from.result from start.result;
                output result: Rows<Int>;
                compute {
                    let type = sample(graph);
                    let edge = Edge { from: type, type: 2 };
                    return merge(edge.from, edge.type);
                }
            }
            output package <- from.result;";
        parse_document(document).unwrap();
        for word in RESERVED {
            let refused = parse_document(&format!("fn f({word}: Int) -> Int {{ return 1; }}"));
            assert!(refused.is_err(), "`{word}` named an argument");
        }
    }

    /// Nested partial early returns and breaks parse as structured `Guard`s
    /// whose fallthrough paths run what follows, while bare values on partial
    /// paths and blocks with no trailing fallback are still refused.
    #[test]
    fn nested_partial_early_exits_parse_as_guards_and_bare_values_are_refused() {
        let doc = parse_document(
            "kernel t.k@1 { requires { field.write; } output result: Rows<Int>; compute { let i = element(); if i > 1 { if i == 50 { return 1; } } return 7; } }",
        )
        .unwrap();
        assert!(matches!(
            doc.kernels[0].compute.result.kind,
            ExprKind::Guard { .. }
        ));
        let reserved = parse_document("fn f(until: Int) -> Int { return 1; }").unwrap_err();
        assert!(
            reserved
                .message
                .contains("`until` is a word the language keeps"),
            "{reserved}"
        );
        for written in [
            "if i > 1 && i == 50 { return 1; } return 7;",
            "if i > 1 { if i == 50 { return 1; } else { return 7; } } return 7;",
            "if i > 1 { put(m, 0, i); } return 7;",
            "if i > 1 { let k = i * 2; if k == 50 { return 1; } put(m, 0, k); } return 7;",
            "if i > 1 { if i > 10 { if i == 50 { return 1; } } if i == 2 { return 2; } } return 7;",
            "if i == 1 { return 1; } else if i == 2 { return 2; } return 7;",
            "if i == 1 { put(m, 0, i); } else { return 2; } return 7;",
            "if i == 1 { return 1; } else { put(m, 0, i); } return 7;",
            "if i > 1 { if i == 5 { return 1; } } else if i == 0 { put(m, 0, 0); } else { if i == -1 { return -1; } } return 7;",
            "return loop 8 with a = 0 { if a > 1 { if index() == 3 { break a; } put(m, 0, a); } a + 1 };",
        ] {
            let source = format!(
                "kernel t.k@1 {{ requires {{ field.write; }} memory m: Rows<Int>; output result: Rows<Int>; scan with y = 0 {{ let i = element(); {written} }} }}"
            );
            parse_document(&source).unwrap_or_else(|e| panic!("{written}: {e}"));
        }
        // Missing fallback after a partial early exit is refused.
        for missing_fallback in [
            "if i > 1 { if i == 50 { return 1; } }",
            "if i == 1 { return 1; } else if i == 2 { return 2; }",
            "if i == 1 { put(m, 0, i); } else { return 2; }",
        ] {
            let source = format!(
                "kernel t.k@1 {{ requires {{ field.write; }} memory m: Rows<Int>; output result: Rows<Int>; scan with y = 0 {{ let i = element(); {missing_fallback} }} }}"
            );
            let error = parse_document(&source).unwrap_err();
            assert!(
                error.message.contains("must end with"),
                "{missing_fallback}: {error}"
            );
        }
        // Bare values (not `return` / `break`) mixed with fallthrough are refused.
        for bare in [
            "if i > 1 { if i == 50 { 1 } } return 7;",
            "if i > 1 { put(m, 0, i); } else if i == 0 { 5 } return 7;",
            "if i > 1 { put(m, 0, i); } else { 5 } return 7;",
            "if i > 1 { if i == 50 { return 1; } } else { 5 } return 7;",
        ] {
            let source = format!(
                "kernel t.k@1 {{ requires {{ field.write; }} memory m: Rows<Int>; output result: Rows<Int>; scan with y = 0 {{ let i = element(); {bare} }} }}"
            );
            assert!(
                parse_document(&source).is_err(),
                "expected refusal for: {bare}"
            );
        }
        // Deeply nested partial-exit `if`s parse in linear time.
        let depth = 80;
        let deep_source = format!(
            "kernel t.k@1 {{ requires {{ field.write; }} output result: Rows<Int>; compute {{ let i = element(); {}return 1;{} return 0; }} }}",
            "if i > 0 { ".repeat(depth),
            " }".repeat(depth),
        );
        let started = std::time::Instant::now();
        parse_document(&deep_source).unwrap();
        assert!(started.elapsed() < std::time::Duration::from_secs(2));
    }

    const GRAYSCALE: &str = r#"
kernel image.grayscale@1 {
    requires { field.read; field.write; }
    input source: Image;
    param amount: Float = 1.0;
    output result: Image;
    // luminance helper
    fn luma(c: Vec4) -> Float {
        return c.r * 0.2126 + c.g * 0.7152 + c.b * 0.0722;
    }
    compute {
        let c = sample(source);
        let g = luma(c);
        return mix(c, vec4(g, g, g, c.a), amount);
    }
}
"#;

    #[test]
    fn parses_the_grayscale_kernel() {
        let kernel = parse(GRAYSCALE).unwrap();
        assert_eq!(kernel.id.as_ref().unwrap().value, "image.grayscale@1");
        assert_eq!(
            kernel
                .requires
                .iter()
                .map(|r| r.value.as_str())
                .collect::<Vec<_>>(),
            ["field.read", "field.write"]
        );
        assert_eq!(kernel.inputs[0].name.value, "source");
        assert_eq!(kernel.params[0].ty.value, "Float");
        assert_eq!(kernel.outputs[0].ty.value, "Image");
        assert_eq!(kernel.functions[0].name.value, "luma");
        assert_eq!(kernel.functions[0].args[0].1.value, "Vec4");
        assert_eq!(kernel.compute.lets.len(), 2);
        let ExprKind::Call(name, args) = &kernel.compute.result.kind else {
            panic!("expected a call");
        };
        assert_eq!(name, "mix");
        assert_eq!(args.len(), 3);
    }

    #[test]
    fn bit_operators_bind_between_comparison_and_arithmetic() {
        let kernel = parse("kernel t.k@1 { compute { return a & b == c << 1 + d | e; } }").unwrap();
        let ExprKind::Binary(BinaryOp::Equal, left, right) = &kernel.compute.result.kind else {
            panic!("expected `==` at the top");
        };
        assert!(matches!(left.kind, ExprKind::Binary(BinaryOp::BitAnd, ..)));
        let ExprKind::Binary(BinaryOp::BitOr, shifted, _) = &right.kind else {
            panic!("expected `|` below `==`");
        };
        let ExprKind::Binary(BinaryOp::Shl, _, count) = &shifted.kind else {
            panic!("expected `<<` below `|`");
        };
        assert!(matches!(count.kind, ExprKind::Binary(BinaryOp::Add, ..)));
    }

    #[test]
    fn precedence_and_unary_operators() {
        let kernel = parse(
            "kernel t.k@1 { compute { return -a.x * 2.0 + b / (c - 1) < 3.0 && !d || e == f; } }",
        )
        .unwrap();
        let ExprKind::Binary(BinaryOp::Or, left, right) = &kernel.compute.result.kind else {
            panic!("expected `||` at the top");
        };
        assert!(matches!(right.kind, ExprKind::Binary(BinaryOp::Equal, ..)));
        let ExprKind::Binary(BinaryOp::And, compare, not) = &left.kind else {
            panic!("expected `&&` below `||`");
        };
        assert!(matches!(not.kind, ExprKind::Not(_)));
        let ExprKind::Binary(BinaryOp::Less, sum, _) = &compare.kind else {
            panic!("expected `<` below `&&`");
        };
        let ExprKind::Binary(BinaryOp::Add, product, quotient) = &sum.kind else {
            panic!("expected `+` below `<`");
        };
        assert!(matches!(product.kind, ExprKind::Binary(BinaryOp::Mul, ..)));
        assert!(matches!(quotient.kind, ExprKind::Binary(BinaryOp::Div, ..)));
        let ExprKind::Binary(_, negated, _) = &product.kind else {
            unreachable!()
        };
        assert!(matches!(negated.kind, ExprKind::Neg(_)));
    }

    #[test]
    fn match_arms_take_values_blocks_and_a_last_underscore() {
        let kernel = parse(
            "kernel t.k@1 { compute {
                let k = match op & 15 { 0 => 1, 1 | -2 => { let x = 2; x }, _ => 0, };
                return k;
            } }",
        )
        .unwrap();
        let ExprKind::Match {
            arms, otherwise, ..
        } = &kernel.compute.lets[0].1.kind
        else {
            panic!("expected a match");
        };
        assert_eq!(arms.len(), 2);
        assert_eq!(
            arms[1].values.iter().map(|v| v.value).collect::<Vec<_>>(),
            [1, -2]
        );
        assert_eq!(arms[1].body.lets.len(), 1);
        assert!(
            otherwise
                .as_ref()
                .is_some_and(|block| block.lets.is_empty())
        );
        let error =
            parse("kernel t.k@1 { compute { return match 1 { 0 => 1, 2 => 3 }; } }").unwrap_err();
        assert!(error.message.contains("`_ => ...`"), "{}", error.message);
        let error =
            parse("kernel t.k@1 { compute { return match 1 { x => 1, _ => 3 }; } }").unwrap_err();
        assert!(
            error.message.contains("integer values"),
            "{}",
            error.message
        );
    }

    #[test]
    fn a_match_arm_takes_a_range_of_values() {
        let kernel = parse(
            "kernel t.k@1 { compute { return match element() { 0..4 => 1, 4..=6 | 9 => 2, -2..0 => 3, _ => 0 }; } }",
        )
        .unwrap();
        let ExprKind::Match { arms, .. } = &kernel.compute.result.kind else {
            panic!("expected a match");
        };
        let values = |arm: &MatchArm| arm.values.iter().map(|v| v.value).collect::<Vec<_>>();
        assert_eq!(values(&arms[0]), [0, 1, 2, 3], "`..` stops before its end");
        assert_eq!(values(&arms[1]), [4, 5, 6, 9], "`..=` takes its end");
        assert_eq!(values(&arms[2]), [-2, -1], "a range may be negative");

        let error = parse("kernel t.k@1 { compute { return match 1 { 4..2 => 1, _ => 0 }; } }")
            .unwrap_err();
        assert!(error.message.contains("holds no values"), "{error}");
        let error = parse("kernel t.k@1 { compute { return match 1 { 0..1000 => 1, _ => 0 }; } }")
            .unwrap_err();
        assert!(error.message.contains("at most 256 values"), "{error}");
        // The parser spreads ranges; the compiler refuses duplicates.
        let kernel =
            parse("kernel t.k@1 { compute { return match 1 { 0..4 => 1, 3 => 2, _ => 0 }; } }")
                .unwrap();
        let ExprKind::Match { arms, .. } = &kernel.compute.result.kind else {
            panic!("expected a match");
        };
        assert_eq!(values(&arms[1]), [3]);
    }

    #[test]
    fn a_let_may_name_the_fields_it_takes() {
        let kernel = parse(
            "kernel t.k@1 { compute { let { x, y: top } = at(rows, 0); let { r, g, b } = color; return vec4(r, g, b, x + top); } }",
        )
        .unwrap();
        let lets = &kernel.compute.lets;
        // A value is bound once under a hidden name; a name is reused.
        assert_eq!(lets[0].0.value, "$0");
        assert!(matches!(lets[0].1.kind, ExprKind::Call(ref name, _) if name == "at"));
        let member = |index: usize| match &lets[index].1.kind {
            ExprKind::Member(value, field) => {
                let ExprKind::Name(name) = &value.kind else {
                    panic!("expected a name");
                };
                (name.clone(), field.clone())
            }
            other => panic!("expected a member, found {other:?}"),
        };
        assert_eq!(lets[1].0.value, "x");
        assert_eq!(member(1), ("$0".to_owned(), "x".to_owned()));
        assert_eq!(lets[2].0.value, "top");
        assert_eq!(member(2), ("$0".to_owned(), "y".to_owned()));
        assert_eq!(member(3), ("color".to_owned(), "r".to_owned()));
        assert_eq!(lets.len(), 6, "three fields and one value, then three");

        let error = parse("kernel t.k@1 { compute { let { } = c; return 1.0; } }").unwrap_err();
        assert!(
            error.message.contains("names at least one field"),
            "{error}"
        );
    }

    #[test]
    fn a_break_ends_its_block_and_a_fn_may_take_type_parameters() {
        let kernel = parse(
            "kernel t.k@1 { fn twice<T, U>(a: T, b: U) -> T { return a; } compute { return loop 8 with a = 0 { if a > 2 { break a; } a + 1 }; } }",
        )
        .unwrap();
        let generics = &kernel.functions[0].generics;
        assert_eq!(generics.len(), 2);
        assert_eq!(generics[0].value, "T");
        assert_eq!(generics[1].value, "U");
        let ExprKind::Loop { body, .. } = &kernel.compute.result.kind else {
            panic!("expected a loop");
        };
        // The guard makes the `break` the block's result on one side and
        // the rest of the block on the other.
        let ExprKind::If { then, .. } = &body.result.kind else {
            panic!("expected a guard");
        };
        assert!(matches!(then.result.kind, ExprKind::Break(_)));

        let error = parse("kernel t.k@1 { compute { let break = 1; return break; } }").unwrap_err();
        assert!(error.message.contains("a binding name"), "{error}");
        let error =
            parse("kernel t.k@1 { fn f<>(a: Int) -> Int { return a; } compute { return f(1); } }")
                .unwrap_err();
        assert!(
            error.message.contains("at least one type parameter"),
            "{}",
            error.message
        );
    }

    #[test]
    fn if_and_loop_are_expressions() {
        let kernel = parse(
            "kernel t.k@1 { compute {
                let m = loop 64 with s = vec2(0.0, 1.0) until s.y < 0.001 {
                    let d = sdf(s.x);
                    vec2(s.x + d, d)
                };
                let c = if m.y < 0.001 { 1.0 } else if m.x > 9.0 { 0.5 } else { let z = 0.0; z };
                return vec4(c, c, c, 1.0);
            } }",
        )
        .unwrap();
        let ExprKind::Loop {
            count,
            name,
            until,
            body,
            ..
        } = &kernel.compute.lets[0].1.kind
        else {
            panic!("expected a loop");
        };
        assert!(matches!(count.kind, ExprKind::Int(64)));
        assert_eq!(name.value, "s");
        assert!(until.is_some());
        assert_eq!(body.lets.len(), 1);
        let ExprKind::If { otherwise, .. } = &kernel.compute.lets[1].1.kind else {
            panic!("expected an if");
        };
        assert!(matches!(otherwise.result.kind, ExprKind::If { .. }));

        let error = parse("kernel t.k@1 { compute { return if a { 1.0 }; } }").unwrap_err();
        assert!(error.message.contains("`else`"), "{error}");
        let error = parse("kernel t.k@1 { compute { return a < b < c; } }").unwrap_err();
        assert!(error.message.contains("do not chain"), "{error}");
        let error =
            parse("kernel t.k@1 { compute { return loop 0 with x = 1.0 { x }; } }").unwrap_err();
        assert!(error.message.contains("positive integer bound"), "{error}");
        // An `if` without `else` guards the statements after it.
        let kernel = parse(
            "kernel t.k@1 { fn classify(x: Int) -> Int { if x < 0 { return -1; } let doubled = x * 2; if doubled > 9 { return 9; } return doubled; } compute { return classify(element()); } }",
        )
        .unwrap();
        let ExprKind::If { otherwise, .. } = &kernel.functions[0].body.result.kind else {
            panic!("a guard is an `if` over the rest of the block");
        };
        assert_eq!(
            otherwise.lets.len(),
            1,
            "the rest of the block is its other arm"
        );
        assert!(matches!(otherwise.result.kind, ExprKind::If { .. }));
        // An `if` with both arms is still an expression.
        let kernel = parse(
            "kernel t.k@1 { compute { let a = if element() > 0 { 1 } else { 2 }; return a; } }",
        )
        .unwrap();
        assert!(matches!(kernel.compute.lets[0].1.kind, ExprKind::If { .. }));
        // A word that begins items names a function; a reserved word none.
        let kernel = parse(
            "kernel t.k@1 { fn scatter(a: Float) -> Float { return a * 2.0; } fn merge(a: Float) -> Float { return a + 1.0; } compute { return scatter(merge(1.0)); } }",
        )
        .unwrap();
        assert_eq!(kernel.functions[0].name.value, "scatter");
        assert_eq!(kernel.functions[1].name.value, "merge");
        let error = parse(
            "kernel t.k@1 { fn loop(a: Float) -> Float { return a; } compute { return 0.0; } }",
        )
        .unwrap_err();
        assert!(error.message.contains("keeps for itself"), "{error}");
        let error = parse(
            "kernel t.k@1 { fn until(a: Bool) -> Bool { return a; } compute { return 0.0; } }",
        )
        .unwrap_err();
        assert!(error.message.contains("keeps for itself"), "{error}");
        // A count that is not a literal is an expression, read once.
        let kernel =
            parse("kernel t.k@1 { param n: Int = 4; compute { return loop n * 2 with x = 1.0 { x + 1.0 }; } }")
                .unwrap();
        let ExprKind::Loop { count, .. } = &kernel.compute.result.kind else {
            panic!("expected a loop");
        };
        assert!(matches!(count.kind, ExprKind::Binary(..)));
    }

    #[test]
    fn errors_carry_positions() {
        let error = parse("kernel image.blur { }").unwrap_err();
        assert_eq!(
            error.span,
            Span {
                line: 1,
                column: 19
            }
        );
        assert!(error.message.contains("version"), "{error}");

        let error = parse("kernel t.k@1 {\n  input source Image;\n}").unwrap_err();
        assert_eq!(
            error.span,
            Span {
                line: 2,
                column: 16
            }
        );
        assert_eq!(error.message, "expected `:`, found `Image`");

        let error = parse("kernel t.k@1 { input a: Image; }").unwrap_err();
        assert!(error.message.contains("no `compute`"), "{error}");

        let error = parse("kernel t.k@1 { compute { let x = 1 $ 2; return x; } }").unwrap_err();
        assert_eq!(error.message, "unexpected character `$`");
    }
}

#[cfg(test)]
mod document_tests {
    use super::*;

    #[test]
    fn a_package_manifest_names_the_package_and_the_versions_it_needs() {
        let document =
            parse_document("package nes_fx@2 { language = 1; ir = 1; }\nuse \"kernels/\";")
                .unwrap();
        let package = document.package.unwrap();
        assert_eq!(package.id.value, "nes_fx@2");
        assert_eq!((package.language, package.ir), (1, 1));
        assert_eq!(document.uses.len(), 1);
        let error = parse_document("package nes_fx@1 { language = 1; }").unwrap_err();
        assert!(error.message.contains("`ir`"), "{error}");
        let error =
            parse_document("package nes_fx@1 { language = 1; ir = 1; color = 2; }").unwrap_err();
        assert!(error.message.contains("not `color`"), "{error}");
        let error = parse_document("package nes_fx { language = 1; ir = 1; }").unwrap_err();
        assert!(error.message.contains("`@`"), "{error}");
    }

    #[test]
    fn a_node_may_take_a_keyword_for_its_name() {
        let document = parse_document(
            "node scan: kernel { requires { field.write; } output result: Rows<Int>; domain = 4; compute { return 0; } }
             node input: kernel { requires { field.read; field.write; } input previous: Rows<Int> <- scan.result; output result: Rows<Int>; compute { return sample(previous); } }
             output result <- input.result;",
        )
        .unwrap();
        let names: Vec<&str> = document
            .nodes
            .iter()
            .map(|n| n.name.value.as_str())
            .collect();
        assert_eq!(names, vec!["scan", "input"]);
        let error = parse_document("node scan kernel { }").unwrap_err();
        assert!(error.message.contains("`:`"), "{error}");
        // `kernel` and `graph` followed by `.` begin a Kernel's id.
        let document = parse_document(
            "node a: graph.one@1 { domain = 1; } node b: kernel.two@1 { domain = 1; }",
        )
        .unwrap();
        let ids: Vec<String> = document
            .nodes
            .iter()
            .map(|n| match &n.kind {
                NodeKind::Reference(id) => id.value.clone(),
                _ => panic!("a reference"),
            })
            .collect();
        assert_eq!(ids, vec!["graph.one@1", "kernel.two@1"]);
    }

    #[test]
    fn no_kernel_parameter_is_named_what_a_node_sets_itself() {
        for name in ["domain", "async", "awake"] {
            let error = parse(&format!(
                "kernel t.k@1 {{ param {name}: Int = 1; compute {{ return 0; }} }}"
            ))
            .unwrap_err();
            assert!(error.message.contains("a node sets"), "{error}");
        }
    }

    #[test]
    fn document_structs_are_shared_by_every_kernel() {
        let document = parse_document(
            "struct P { x: Float; }
             kernel a.k@1 { requires { field.write; } output r: Rows<P>; compute { return P { x: 1.0 }; } }
             node b: kernel { requires { field.read; field.write; } input p: Rows<P> <- a.r; output r: Rows<P>; struct Q { y: Int; } compute { return sample(p); } }
             output r <- b.r;",
        )
        .unwrap();
        assert_eq!(document.structs.len(), 1);
        assert_eq!(document.kernels[0].structs[0].name.value, "P");
        let NodeKind::Inline(kernel) = &document.nodes[0].kind else {
            panic!("inline");
        };
        assert_eq!(
            kernel
                .structs
                .iter()
                .map(|s| s.name.value.as_str())
                .collect::<Vec<_>>(),
            ["P", "Q"]
        );
    }

    #[test]
    fn document_functions_are_shared_and_may_take_fields() {
        let document = parse_document(
            "fn twice(x: Float) -> Float { return x * 2.0; }
             fn peek(f: Grid<Float>, c: Vec2) -> Float { return at(f, c); }
             kernel a.k@1 { requires { field.write; } output r: Rows<Float>; fn own(x: Float) -> Float { return x; } compute { return twice(1.0); } }",
        )
        .unwrap();
        assert_eq!(document.functions.len(), 2);
        assert_eq!(document.functions[1].args[0].1.value, "Grid<Float>");
        assert_eq!(
            document.kernels[0]
                .functions
                .iter()
                .map(|f| f.name.value.as_str())
                .collect::<Vec<_>>(),
            ["twice", "peek", "own"]
        );
    }

    #[test]
    fn an_if_of_statements_alone_does_them_and_goes_on() {
        let kernel = |body: &str| {
            parse(&format!(
                "kernel t.k@1 {{ requires {{ field.write; }} output result: Rows<Int>; compute {{ {body} }} }}"
            ))
        };
        // Statements alone, bare, with `else` and `else if`; an empty
        // arm counts.
        for body in [
            "let x = 1; if x > 0 { let y = 2; } return x;",
            "if element() > 0 { let a = 1; } else { let b = 2; } return 0;",
            "if element() == 0 { } else if element() == 1 { let c = 3; } else { } return 1;",
        ] {
            kernel(body).unwrap_or_else(|error| panic!("{body}: {error}"));
        }
        // A guard: `return` in the arm, the rest the other arm.
        let guard = kernel("if element() == 0 { return 5; } return 6;").unwrap();
        assert!(matches!(guard.compute.result.kind, ExprKind::If { .. }));
        // Refused: arms of which one alone gives a value, and a block
        // ending in statements.
        let error = kernel("if element() > 0 { let y = 2; } else { 5 }; return 0;").unwrap_err();
        assert!(error.message.contains("statements too"), "{error}");
        let error = kernel("if element() > 0 { let y = 2; }").unwrap_err();
        assert!(error.message.contains("must end with"), "{error}");
    }

    #[test]
    fn a_type_nested_past_the_limit_is_an_error() {
        let deep = crate::MAX_NESTING + 1;
        let ty = format!("{}Int{}", "[".repeat(deep), "; 1]".repeat(deep));
        let error = parse(&format!(
            "kernel t.k@1 {{ requires {{ field.write; }} param p: {ty} = 0; output result: Rows<Int>; compute {{ return 0; }} }}"
        ))
        .unwrap_err();
        assert!(error.message.contains("deep"), "{error}");
    }

    #[test]
    fn what_nests_past_the_limit_is_an_error_and_what_does_not_reads_once() {
        let kernel = |body: String| {
            parse(&format!(
                "kernel t.k@1 {{ requires {{ field.write; }} output result: Rows<Int>; compute {{ {body} }} }}"
            ))
        };
        let deep = crate::MAX_NESTING + 10;
        for body in [
            format!("return element(){};", " + 1".repeat(deep)),
            format!("return {}element(){};", "(".repeat(deep), ")".repeat(deep)),
            format!("return {}element();", "-".repeat(deep)),
            format!(
                "return {}element(){};",
                "abs(".repeat(deep),
                ")".repeat(deep)
            ),
            format!(
                "let x = 1; {}let y = 2;{} return x;",
                "if x > 0 { ".repeat(deep),
                " }".repeat(deep)
            ),
        ] {
            let error = kernel(body.clone()).unwrap_err();
            assert!(error.message.contains("deep"), "{error}");
        }
        // Within it, a long chain reads, and `if`s nested a hundred deep
        // read in linear time.
        kernel(format!("return element(){};", " + 1".repeat(200))).unwrap();
        let ifs = 100;
        let started = std::time::Instant::now();
        kernel(format!(
            "let x = element(); return {}x{};",
            "if x > 0 { ".repeat(ifs),
            " } else { 0 }".repeat(ifs)
        ))
        .unwrap();
        assert!(started.elapsed() < std::time::Duration::from_secs(2));
    }

    #[test]
    fn unfamiliar_glsl_and_rust_habits_give_targeted_guidance_without_reserving_words() {
        let block = |body: &str| {
            parse_document(&format!(
                "kernel t.k@1 {{ requires {{ field.write; }} output result: Rows<Int>; compute {{ {body} }} }}"
            ))
        };
        for (body, expected) in [
            ("let mut x = 1; return x;", "var name = value"),
            ("for i in 0..8 { return i; }", "bounded `loop"),
            (
                "for (int i = 0; i < 8; i = i + 1) { return i; }",
                "bounded `loop",
            ),
            ("while element() < 4 { return 1; }", "bounded `loop"),
            ("const N = 4; return N;", "has no `const`"),
        ] {
            let err = block(body).unwrap_err();
            assert!(
                err.message.contains(expected),
                "body `{body}` gave `{}` (expected `{expected}`)",
                err.message
            );
        }
        // Contextual `var` declarations and assignments parse cleanly, while `var` remains
        // unreserved as a regular variable name (backwards compatible with existing packages).
        block("var x = 1; x += 2; return x;").unwrap();
        block("let var = 1; return var;").unwrap();
        for (doc, expected) in [
            ("const PI = 3.14;", "has no `const` declaration"),
            (
                "float f(float x) { return x; }",
                "declare functions with `fn",
            ),
            ("vec3 tint(vec3 c) { return c; }", "types are capitalized"),
        ] {
            let err = parse_document(doc).unwrap_err();
            assert!(
                err.message.contains(expected),
                "doc `{doc}` gave `{}` (expected `{expected}`)",
                err.message
            );
        }
        // None of these words become reserved; valid uses keep parsing.
        parse_document(
            "fn for(while: Int) -> Int { let mut = while + 1; let const = mut; let var = const; return var; }",
        )
        .unwrap();
    }
}
