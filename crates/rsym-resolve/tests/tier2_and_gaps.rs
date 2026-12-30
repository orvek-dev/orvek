//! Comprehensive end-to-end tests covering:
//! - Gap 1: Tier 2 `rsym-ty` (`ra-ap-rustc_next_trait_solver`) generic bounds & supertraits,
//!   closure/iterator chains, `.await` (`async fn`, `Future`, `IntoFuture`), custom multi-hop
//!   `Deref` chains, `for x in xs` (`IntoIterator::Item`), pattern destructuring (`let`, `if let`,
//!   `match`), strict Autoderef + Inherent vs Trait-in-Scope method probe, instantiated generic
//!   Hover (locals + generic methods/fields), `where`/blanket filtering in `find_impls`, and
//!   Stage 2 receiver-type verification eliminating `.len()` false positives.
//! - Gap 3: Unsaved `DirtyOverlay` live symbol/import/impl resolution + local variable shadowing
//!   `find_refs` & `documentHighlight` (Read/Write).
//! - Gap 4: Jump from `impl Trait for Type` method back to `trait` declaration (`goto_def` +
//!   `goto_declaration`), super-trait method resolution, and viewport-scoped `inlay_hints`.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rsym_index::{IndexOptions, index_workspace};
use rsym_resolve::{DirtyOverlay, HighlightKind, ImplFilter, NavEngine};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempWs(PathBuf);
impl TempWs {
    fn new(tag: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("rsym-tier2-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        let p = rsym_store::canonicalize_clean(&p);
        Self(p)
    }
}
impl Drop for TempWs {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn byte_of_sub(src: &str, needle: &str, sub: &str) -> u32 {
    let base = src
        .find(needle)
        .unwrap_or_else(|| panic!("needle not found: {needle}"));
    let rel = needle
        .find(sub)
        .unwrap_or_else(|| panic!("sub not found: {sub} in {needle}"));
    (base + rel) as u32
}

fn build_fixture() -> (
    TempWs,
    PathBuf,
    PathBuf,
    PathBuf,
    PathBuf,
    String,
    String,
    String,
) {
    let tmp = TempWs::new("full");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "tier2_demo"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();

    let domain_src = r#"/// Represents a customer account.
pub struct Customer {
    pub email: String,
}

impl Customer {
    pub fn domain(&self) -> &str {
        &self.email
    }
}

pub struct Order {
    pub total: i64,
    pub customer: Customer,
}

pub struct Envelope<T> {
    pub payload: T,
    pub seq: u64,
}

pub struct Wrapper<T> {
    pub inner: T,
}

impl<T> Wrapper<T> {
    /// Extract inner value reference.
    pub fn unwrap_inner(&self) -> &T {
        &self.inner
    }
}

pub trait BaseTrait {
    fn base_id(&self) -> u32;
}

pub trait DerivedTrait: BaseTrait {
    fn derived_tag(&self) -> &str;
}

pub trait Drawable {
    fn render(&self);
    fn draw(&self);
}

pub trait HiddenTrait {
    fn draw(&self);
}

pub struct Widget;

impl Widget {
    pub fn render(&self) {}
}

impl Drawable for Widget {
    fn render(&self) {}
    fn draw(&self) {}
}

impl HiddenTrait for Widget {
    fn draw(&self) {}
}

pub trait Marker {}
pub trait AutoReport {
    fn report(&self) -> u32 { 1 }
}

impl<T: Marker> AutoReport for T {}

pub struct Eligible;
impl Marker for Eligible {}

pub struct Ineligible;

pub struct Boxed<T>(pub T);
impl<T: Marker> AutoReport for Boxed<T> {}

pub struct Middle(pub Customer);
impl core::ops::Deref for Middle {
    type Target = Customer;
    fn deref(&self) -> &Customer { &self.0 }
}

pub struct Outer(pub Middle);
impl core::ops::Deref for Outer {
    type Target = Middle;
    fn deref(&self) -> &Middle { &self.0 }
}

pub struct MyBox<T>(pub T);
impl<T> core::ops::Deref for MyBox<T> {
    type Target = T;
    fn deref(&self) -> &T { &self.0 }
}

pub struct MyFut;
impl core::future::Future for MyFut {
    type Output = Order;
}

pub struct ReqBuilder;
impl core::future::IntoFuture for ReqBuilder {
    type Output = Customer;
}

pub struct OrderBatch;
impl core::iter::IntoIterator for OrderBatch {
    type Item = Order;
}

pub struct Alpha;
impl Alpha {
    pub fn len(&self) -> usize { 1 }
}

pub struct Beta;
impl Beta {
    pub fn len(&self) -> usize { 2 }
}

pub struct ExtraUnsavedTarget {
    pub code: u32,
}
"#;

    let other_scope_src = r#"use crate::domain::{HiddenTrait, Widget};

pub fn call_hidden(w: &Widget) {
    w.draw();
}
"#;

    let lib_src = r#"pub mod domain;
pub mod other_scope;

use crate::domain::{
    Alpha, Beta, Customer, DerivedTrait, Drawable, Envelope, MyBox, MyFut, Order, OrderBatch,
    Outer, ReqBuilder, Widget, Wrapper,
};

pub fn generic_bounds<T: DerivedTrait>(item: &T) {
    let _a = item.derived_tag();
    let _b = item.base_id();
}

pub fn generic_where<U>(item: &U)
where
    U: DerivedTrait,
{
    let _c = item.base_id();
}

pub fn iter_chain(orders: Vec<Order>) {
    let emails: Vec<_> = orders
        .iter()
        .filter(|o| o.total > 0)
        .map(|o| &o.customer)
        .collect();
    for c in emails {
        let _e = &c.email;
    }
}

pub async fn fetch_customer() -> Customer {
    Customer { email: String::new() }
}

pub async fn await_and_deref(outer: Outer, mbox: MyBox<Customer>, batch: OrderBatch) {
    let u = fetch_customer().await;
    let _u_em = &u.email;
    let ord = MyFut.await;
    let _ord_tot = ord.total;
    let cust = ReqBuilder.await;
    let _cust_em = &cust.email;
    let _deref_em = &outer.email;
    let _deref_dom = outer.domain();
    let _box_em = &mbox.email;
    for b_ord in batch {
        let _bt = b_ord.total;
    }
}

pub fn patterns_and_generics(
    env: Envelope<Customer>,
    maybe_env: Option<Envelope<Customer>>,
    res: Result<Customer, u32>,
    cust: Customer,
) {
    let Envelope { payload, seq: renamed_seq } = env;
    let _pe = &payload.email;
    let _rs = renamed_seq;
    if let Some(Envelope { payload: inner_cust, .. }) = maybe_env {
        let _ie = &inner_cust.email;
    }
    match res {
        Ok(ok_cust) => {
            let _oe = &ok_cust.email;
        }
        Err(_) => {}
    }
    let w = Wrapper { inner: cust };
    let _wi = w.unwrap_inner();
    let _wf = &w.inner;
}

pub fn method_probe_check(w: &Widget) {
    w.render();
    w.draw();
}

pub fn len_disambiguation(a: &Alpha, b: &Beta, v: &Vec<u32>) -> usize {
    a.len() + b.len() + v.len()
}

pub fn shadow_locals(mut acc: i32) -> i32 {
    let val = acc + 1;
    acc += val;
    let val = val * 2;
    val + acc
}
"#;

    let domain_path = ws.join("src/domain.rs");
    let other_path = ws.join("src/other_scope.rs");
    let lib_path = ws.join("src/lib.rs");
    fs::write(&domain_path, domain_src).unwrap();
    fs::write(&other_path, other_scope_src).unwrap();
    fs::write(&lib_path, lib_src).unwrap();

    let world_path = tmp.0.join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir,
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .expect("index tier2 fixture");

    (
        tmp,
        world_path,
        domain_path,
        other_path,
        lib_path,
        domain_src.to_owned(),
        other_scope_src.to_owned(),
        lib_src.to_owned(),
    )
}

#[test]
fn tier2_solver_inference_method_probe_hover_blankets_and_refs() {
    let (_tmp, world_path, domain_path, other_path, lib_path, domain_src, other_src, lib_src) =
        build_fixture();
    let engine = NavEngine::open(&world_path).expect("open world");

    // 1. Generic parameter bounds `T: DerivedTrait` + transitive supertrait `BaseTrait`!
    let d1 = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(&lib_src, "item.derived_tag()", "derived_tag"),
            None,
        )
        .unwrap();
    assert_eq!(d1[0].name, "derived_tag");
    assert_eq!(
        std::path::Path::new(&d1[0].location.file),
        domain_path.as_path()
    );

    let d2 = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(&lib_src, "item.base_id()", "base_id"),
            None,
        )
        .unwrap();
    assert_eq!(d2[0].name, "base_id");

    let d3 = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(&lib_src, "let _c = item.base_id()", "base_id"),
            None,
        )
        .unwrap();
    assert_eq!(d3[0].name, "base_id");

    // 2. Closure / Iterator chains: `.iter().filter(|o| o.total).map(|o| &o.customer).collect()` + `for c in emails`!
    let f_tot = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(&lib_src, "o.total > 0", "total"),
            None,
        )
        .unwrap();
    assert_eq!(f_tot[0].name, "total");
    assert_eq!(f_tot[0].kind, "field");

    let f_cust = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(&lib_src, "&o.customer", "customer"),
            None,
        )
        .unwrap();
    assert_eq!(f_cust[0].name, "customer");
    assert_eq!(f_cust[0].kind, "field");

    let f_email = engine
        .goto_def_at_offset(&lib_path, byte_of_sub(&lib_src, "&c.email", "email"), None)
        .unwrap();
    assert_eq!(f_email[0].name, "email");
    assert_eq!(f_email[0].kind, "field");

    let h_emails = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(&lib_src, "for c in emails", "emails"),
            None,
        )
        .unwrap()
        .expect("hover emails");
    assert_eq!(h_emails.def.kind, "local");
    assert_eq!(
        h_emails.instantiated_type.as_deref(),
        Some("Vec<&Customer>")
    );

    // 3. `.await` (`async fn`, `Future::Output`, `IntoFuture::Output`)!
    let a1 = engine
        .goto_def_at_offset(&lib_path, byte_of_sub(&lib_src, "&u.email", "email"), None)
        .unwrap();
    assert_eq!(a1[0].name, "email");
    assert_eq!(a1[0].kind, "field");

    let a2 = engine
        .goto_def_at_offset(&lib_path, byte_of_sub(&lib_src, "ord.total", "total"), None)
        .unwrap();
    assert_eq!(a2[0].name, "total");
    assert_eq!(a2[0].kind, "field");

    let a3 = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(&lib_src, "&cust.email", "email"),
            None,
        )
        .unwrap();
    assert_eq!(a3[0].name, "email");

    // 4. Custom multi-hop `Deref` chains (`Outer -> Middle -> Customer`) + generic `MyBox<Customer>`!
    let dr1 = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(&lib_src, "&outer.email", "email"),
            None,
        )
        .unwrap();
    assert_eq!(dr1[0].name, "email");
    assert_eq!(dr1[0].kind, "field");

    let dr2 = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(&lib_src, "outer.domain()", "domain"),
            None,
        )
        .unwrap();
    assert_eq!(dr2[0].name, "domain");
    assert_eq!(dr2[0].kind, "fn");

    let dr3 = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(&lib_src, "&mbox.email", "email"),
            None,
        )
        .unwrap();
    assert_eq!(dr3[0].name, "email");

    // 5. `for b_ord in batch` (`IntoIterator::Item` via `rustc_next_trait_solver`)!
    let fi = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(&lib_src, "b_ord.total", "total"),
            None,
        )
        .unwrap();
    assert_eq!(fi[0].name, "total");
    assert_eq!(fi[0].kind, "field");

    // 6. Pattern destructuring (`let Envelope { payload, seq: renamed_seq }`, `if let`, `match`)!
    let p1 = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(&lib_src, "&payload.email", "email"),
            None,
        )
        .unwrap();
    assert_eq!(p1[0].name, "email");

    let p2 = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(&lib_src, "&inner_cust.email", "email"),
            None,
        )
        .unwrap();
    assert_eq!(p2[0].name, "email");

    let p3 = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(&lib_src, "&ok_cust.email", "email"),
            None,
        )
        .unwrap();
    assert_eq!(p3[0].name, "email");

    // 7. Instantiated generic type display on Hover (local `w`, generic method `unwrap_inner`, generic field `inner`)!
    let hw = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(&lib_src, "let _wi = w.unwrap_inner()", "w."),
            None,
        )
        .unwrap()
        .expect("hover w");
    assert_eq!(hw.instantiated_type.as_deref(), Some("Wrapper<Customer>"));
    assert_eq!(hw.def.signature, "let w: Wrapper<Customer>");

    let hm = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(&lib_src, "w.unwrap_inner()", "unwrap_inner"),
            None,
        )
        .unwrap()
        .expect("hover unwrap_inner");
    assert_eq!(hm.def.name, "unwrap_inner");
    assert!(
        hm.instantiated_type
            .as_deref()
            .is_some_and(|s| s.contains("Customer")),
        "expected instantiated return type with Customer, got {:?}",
        hm.instantiated_type
    );

    let hf = engine
        .hover_at_offset(&lib_path, byte_of_sub(&lib_src, "&w.inner", "inner"), None)
        .unwrap()
        .expect("hover w.inner");
    assert_eq!(hf.def.name, "inner");
    assert_eq!(hf.instantiated_type.as_deref(), Some("Customer"));

    // 8. Strict Rust Autoderef + Inherent vs Trait-in-Scope Method Probe!
    // In `lib.rs`: `Drawable` is in scope, `HiddenTrait` is NOT. Inherent `Widget::render` MUST shadow `Drawable::render`!
    let mp_render = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(&lib_src, "w.render()", "render"),
            None,
        )
        .unwrap();
    let inherent_render_line = domain_src
        .lines()
        .position(|l| l.contains("pub fn render(&self)"))
        .unwrap() as u32
        + 1;
    assert_eq!(
        mp_render[0].location.line, inherent_render_line,
        "inherent render must shadow trait render"
    );

    let mp_draw_drawable = engine
        .goto_def_at_offset(&lib_path, byte_of_sub(&lib_src, "w.draw()", "draw"), None)
        .unwrap();
    let drawable_impl_draw_line = domain_src
        .lines()
        .enumerate()
        .find(|(i, l)| *i > 50 && l.contains("fn draw(&self) {}"))
        .unwrap()
        .0 as u32
        + 1;
    assert_eq!(
        mp_draw_drawable[0].location.line, drawable_impl_draw_line,
        "lib.rs has Drawable in scope, must pick Drawable::draw"
    );

    // In `other_scope.rs`: ONLY `HiddenTrait` is in scope! `w.draw()` MUST pick `HiddenTrait::draw`!
    let mp_draw_hidden = engine
        .goto_def_at_offset(
            &other_path,
            byte_of_sub(&other_src, "w.draw()", "draw"),
            None,
        )
        .unwrap();
    assert_ne!(
        mp_draw_hidden[0].location.line, drawable_impl_draw_line,
        "other_scope.rs has HiddenTrait in scope, must pick HiddenTrait::draw, not Drawable::draw"
    );

    // 9. `where` & blanket impl filtering on `find_impls` via `rustc_next_trait_solver`!
    let elig_impls = engine.find_impls("Eligible", ImplFilter::ForType, 50);
    assert!(
        elig_impls
            .iter()
            .any(|i| i.trait_name.as_deref() == Some("AutoReport")),
        "Eligible implements Marker, so blanket `impl<T: Marker> AutoReport for T` MUST apply! got: {elig_impls:?}"
    );
    let inelig_impls = engine.find_impls("Ineligible", ImplFilter::ForType, 50);
    assert!(
        !inelig_impls
            .iter()
            .any(|i| i.trait_name.as_deref() == Some("AutoReport")),
        "Ineligible does NOT implement Marker, so blanket AutoReport MUST be excluded! got: {inelig_impls:?}"
    );
    let boxed_ok = engine.find_impls("Boxed<Eligible>", ImplFilter::ForType, 50);
    assert!(
        boxed_ok
            .iter()
            .any(|i| i.trait_name.as_deref() == Some("AutoReport")),
        "Boxed<Eligible> satisfies T: Marker, must include AutoReport! got: {boxed_ok:?}"
    );
    let boxed_bad = engine.find_impls("Boxed<Ineligible>", ImplFilter::ForType, 50);
    assert!(
        !boxed_bad
            .iter()
            .any(|i| i.trait_name.as_deref() == Some("AutoReport")),
        "Boxed<Ineligible> violates T: Marker, must exclude AutoReport! got: {boxed_bad:?}"
    );

    // 10. Stage 2 Receiver-Type Semantic Verification in `find_refs` (eliminates `.len()` false positives!)
    let alpha_len_off = byte_of_sub(&domain_src, "pub fn len(&self) -> usize { 1 }", "len");
    let refs = engine
        .find_refs_at_offset(&domain_path, alpha_len_off, None, 50)
        .unwrap();
    assert_eq!(
        refs.hits.len(),
        1,
        "expected ONLY a.len() (excluding b.len() & v.len()), got: {:?}",
        refs.hits
    );
    assert!(refs.hits[0].snippet.contains("a.len()"));
    // Verify col points to `a.len()`, NOT `b.len()` or `v.len()`!
    let line_txt = lib_src
        .lines()
        .nth((refs.hits[0].line - 1) as usize)
        .unwrap();
    let expected_col = line_txt.find("a.len()").unwrap() as u32 + 3; // 1-based col of `len`
    assert_eq!(refs.hits[0].col, expected_col);
}

#[test]
fn dirty_overlay_locals_highlights_declaration_and_inlay_hints() {
    let (_tmp, world_path, domain_path, _other_path, lib_path, domain_src, _other_src, lib_src) =
        build_fixture();
    let engine = NavEngine::open(&world_path).expect("open world");

    // 1. Gap 4: Jump from `impl Drawable for Widget { fn draw }` back to `trait Drawable { fn draw }`!
    let impl_draw_off = {
        let impl_pos = domain_src.find("impl Drawable for Widget").unwrap();
        let rel = domain_src[impl_pos..].find("fn draw").unwrap() + 3;
        (impl_pos + rel) as u32
    };
    let trait_draw_line = domain_src
        .lines()
        .position(|l| l.contains("fn draw(&self);"))
        .unwrap() as u32
        + 1;

    let def_to_trait = engine
        .goto_def_at_offset(&domain_path, impl_draw_off, None)
        .unwrap();
    assert_eq!(def_to_trait[0].name, "draw");
    assert_eq!(
        def_to_trait[0].location.line, trait_draw_line,
        "goto_def on trait-impl method jumps to trait decl"
    );

    let decl_from_call = engine
        .goto_declaration_at_offset(&lib_path, byte_of_sub(&lib_src, "w.draw()", "draw"), None)
        .unwrap();
    assert_eq!(decl_from_call[0].name, "draw");
    assert_eq!(
        decl_from_call[0].location.line, trait_draw_line,
        "goto_declaration on trait-impl method call jumps to trait decl"
    );

    // 2. Gap 3: Local variable shadowing `find_refs` & `documentHighlight` (Read/Write)!
    let first_val_off = byte_of_sub(&lib_src, "let val = acc + 1;", "val");
    let local_refs = engine
        .find_refs_at_offset(&lib_path, first_val_off, None, 50)
        .unwrap();
    // References to first `val`: `acc += val` AND RHS of `let val = val * 2` (NOT final `val + acc`!)
    assert_eq!(
        local_refs.hits.len(),
        2,
        "first `val` refs: {:?}",
        local_refs.hits
    );

    let highlights = engine
        .document_highlights_at_offset(&lib_path, first_val_off, None)
        .unwrap();
    assert_eq!(
        highlights.len(),
        3,
        "decl(Write) + 2 reads: {:?}",
        highlights
    );
    assert_eq!(highlights[0].kind, HighlightKind::Write);
    assert_eq!(highlights[1].kind, HighlightKind::Read);
    assert_eq!(highlights[2].kind, HighlightKind::Read);

    // 3. Gap 3: Live unsaved `DirtyOverlay` resolving newly typed `use` + `struct` + `impl` BEFORE `didSave`!
    let unsaved_lib = format!(
        "use crate::domain::ExtraUnsavedTarget;\n\
         /// Brand-new unsaved helper.\n\
         pub struct UnsavedLive {{\n\
             pub count: u32,\n\
         }}\n\
         impl UnsavedLive {{\n\
             pub fn boom(&self) -> u32 {{ self.count }}\n\
         }}\n\
         pub fn test_unsaved(t: ExtraUnsavedTarget, u: UnsavedLive) -> u32 {{\n\
             t.code + u.boom()\n\
         }}\n\
         {lib_src}"
    );
    let mut ov = DirtyOverlay::new();
    let of = engine
        .parse_overlay_file(&lib_path, Arc::from(unsaved_lib.as_str()))
        .expect("parse overlay");
    ov.insert(of);

    let live_use = engine
        .goto_def_with_overlay(
            &lib_path,
            byte_of_sub(&unsaved_lib, "t: ExtraUnsavedTarget", "ExtraUnsavedTarget"),
            Some(&unsaved_lib),
            Some(&ov),
        )
        .unwrap();
    assert_eq!(live_use[0].name, "ExtraUnsavedTarget");

    let live_struct = engine
        .goto_def_with_overlay(
            &lib_path,
            byte_of_sub(&unsaved_lib, "u: UnsavedLive", "UnsavedLive"),
            Some(&unsaved_lib),
            Some(&ov),
        )
        .unwrap();
    assert_eq!(live_struct[0].name, "UnsavedLive");

    let live_method = engine
        .goto_def_with_overlay(
            &lib_path,
            byte_of_sub(&unsaved_lib, "u.boom()", "boom"),
            Some(&unsaved_lib),
            Some(&ov),
        )
        .unwrap();
    assert_eq!(live_method[0].name, "boom");

    let live_hover = engine
        .hover_with_overlay(
            &lib_path,
            byte_of_sub(&unsaved_lib, "u: UnsavedLive", "UnsavedLive"),
            Some(&unsaved_lib),
            Some(&ov),
        )
        .unwrap()
        .expect("hover unsaved struct");
    assert_eq!(live_hover.doc.as_deref(), Some("Brand-new unsaved helper."));

    // 4. Gap 4: Viewport-scoped read-only type `inlay_hints`!
    let hints = engine
        .inlay_hints_for_range(&lib_path, 0, lib_src.len() as u32, None)
        .unwrap();
    assert!(
        hints.iter().any(|h| h.label == ": Wrapper<Customer>"),
        "expected inlay hint `: Wrapper<Customer>`, got: {hints:?}"
    );
    assert!(
        hints.iter().any(|h| h.label == ": &Order"),
        "expected closure param inlay hint `: &Order`, got: {hints:?}"
    );
}

#[test]
fn resolver_cyclic_globs_supertraits_and_aliases_never_overflow() {
    let tmp = TempWs::new("cyclic-resolver");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"cyc_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_src = r#"
pub mod a {
    pub use crate::b::*;
    pub struct Node;
    impl MissingTrait for Node {}
    pub trait SubTrait: SuperTrait {}
    pub trait SuperTrait: SubTrait {}
    pub type LoopA = LoopB;
    pub type LoopB = LoopA;
    pub enum Color {
        Red,
        Blue,
    }
}

pub mod b {
    pub use crate::a::*;
    pub use crate::a::Node::*;
    pub use crate::a::Color::*;
}

pub fn probe(n: a::Node, x: a::LoopA, d: &dyn a::SubTrait) {
    let _ = b::Red;
    let _ = a::Node::missing_assoc();
    let _ = n.missing_method();
    let _ = d.missing_trait_method();
    let _ = x;
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // Enum glob import `use crate::a::Color::*;` MUST still resolve `b::Red` -> `Color::Red`!
    let red_defs = engine
        .goto_def_at_offset(&lib_path, byte_of_sub(lib_src, "b::Red", "Red"), None)
        .unwrap();
    assert!(
        red_defs.iter().any(|h| h.name == "Red"),
        "glob enum variant must still resolve: {red_defs:?}"
    );

    // None of the cyclic globs / super-traits / aliases / struct-glob assoc lookups may stack-overflow!
    let _ = engine.goto_def_at_offset(
        &lib_path,
        byte_of_sub(lib_src, "a::Node::missing_assoc()", "missing_assoc"),
        None,
    );
    let _ =
        engine.goto_type_def_at_offset(&lib_path, byte_of_sub(lib_src, "let _ = x;", "x"), None);
    let _ = engine.goto_def_at_offset(
        &lib_path,
        byte_of_sub(lib_src, "n.missing_method()", "missing_method"),
        None,
    );
    let _ = engine.goto_def_at_offset(
        &lib_path,
        byte_of_sub(lib_src, "d.missing_trait_method()", "missing_trait_method"),
        None,
    );
    let _ = engine.hover_at_offset(&lib_path, byte_of_sub(lib_src, "let _ = x;", "x"), None);
}

#[test]
fn probe_precedence_multi_derive_ref_blanket_if_let_macro_hover_and_refs() {
    let tmp = TempWs::new("review-regs");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"reg_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();

    let lib_src = r#"
pub trait Clone {}
pub trait Debug {}
pub trait Deref { type Target; fn deref(&self) -> &Self::Target; }
pub trait NeedBoth {}
impl<T: Clone + Debug> NeedBoth for T {}

pub trait RefOnlyTrait { fn ref_only(&self) -> u32; }
impl<T> RefOnlyTrait for &T { fn ref_only(&self) -> u32 { 1 } }

pub trait BlanketExt {
    fn clash(&self) -> &'static str;
    fn own_clash(&self) -> &'static str;
}
impl<T> BlanketExt for T {
    fn clash(&self) -> &'static str { "blanket" }
    fn own_clash(&self) -> &'static str { "blanket_own" }
}

pub struct Inner;
impl Inner {
    pub fn clash(&self) -> u32 { 42 }
    pub fn inner_only(&self) -> u32 { 42 }
}

pub struct SmartWrap(pub Inner);
impl SmartWrap {
    pub fn own_clash(&self) -> u32 { 7 }
}
impl Deref for SmartWrap {
    type Target = Inner;
    fn deref(&self) -> &Inner { &self.0 }
}

#[derive(Clone, Debug)]
pub struct MultiDerived;

pub struct OwnedOnly;

pub mod glob_src {
    pub struct GlobTarget;
}

pub fn u() {
    u();
}

pub fn fib(n: u32) -> u32 { if n < 2 { n } else { fib(n - 1) } }

pub fn test_semantics(sw: SmartWrap, opt: Option<&str>) -> u32 {
    // 1a. Strict `rustc` Method Probe precedence:
    let _b = sw.clash();
    let _o = sw.own_clash();
    let c = sw.inner_only();

    // 2. `if let` binding must NOT leak into `else`!
    let tag: u32 = 99;
    if let Some(tag) = opt {
        assert_eq!(tag, "hi");
    } else {
        let _ = tag;
    }

    // 3. Hover on local inside function-body macro token tree.
    assert_eq!(c, 42);
    c
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // 1. Strict `rustc` Method Probe precedence:
    //    (a) `sw.clash()` -> `BlanketExt::clash` on outer step beats `Inner::clash` on `Deref::Target`!
    //    (b) `sw.own_clash()` -> inherent `SmartWrap::own_clash` beats trait `BlanketExt::own_clash` on SAME step!
    //    (c) `sw.inner_only()` -> derefs to `Inner::inner_only`!
    let blanket_clash_line = lib_src
        .lines()
        .position(|l| l.contains("fn clash(&self) -> &'static str { \"blanket\" }"))
        .unwrap() as u32
        + 1;
    let clash_defs = engine
        .goto_def_at_offset(&lib_path, byte_of_sub(lib_src, "sw.clash()", "clash"), None)
        .unwrap();
    assert_eq!(
        clash_defs[0].location.line, blanket_clash_line,
        "rustc rule: trait on outer deref step beats inherent on Deref::Target: {clash_defs:?}"
    );
    let own_clash_line = lib_src
        .lines()
        .position(|l| l.contains("pub fn own_clash(&self) -> u32"))
        .unwrap() as u32
        + 1;
    let own_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "sw.own_clash()", "own_clash"),
            None,
        )
        .unwrap();
    assert_eq!(
        own_defs[0].location.line, own_clash_line,
        "rustc rule: inherent method beats trait method on same deref step: {own_defs:?}"
    );
    let inner_only_line = lib_src
        .lines()
        .position(|l| l.contains("pub fn inner_only(&self) -> u32"))
        .unwrap() as u32
        + 1;
    let inner_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "sw.inner_only()", "inner_only"),
            None,
        )
        .unwrap();
    assert_eq!(
        inner_defs[0].location.line, inner_only_line,
        "Deref::Target inherent method must still resolve: {inner_defs:?}"
    );

    // 2. Multi-`#[derive(Clone, Debug)]` proves `impl<T: Clone + Debug> NeedBoth for T`
    //    AND emits distinct `Clone` / `Debug` trait impls (never literal `"derive"`!).
    let md_impls = engine.find_impls("MultiDerived", ImplFilter::ForType, 50);
    assert!(
        md_impls
            .iter()
            .any(|i| i.trait_name.as_deref() == Some("NeedBoth")),
        "multi-derive `#[derive(Clone, Debug)]` must satisfy `impl<T: Clone + Debug> NeedBoth for T`: {md_impls:?}"
    );
    assert!(
        md_impls
            .iter()
            .any(|i| i.trait_name.as_deref() == Some("Clone")
                && i.signature == "impl Clone for MultiDerived /* derived */"),
        "expected distinct Clone derived impl: {md_impls:?}"
    );
    assert!(
        md_impls
            .iter()
            .any(|i| i.trait_name.as_deref() == Some("Debug")
                && i.signature == "impl Debug for MultiDerived /* derived */"),
        "expected distinct Debug derived impl: {md_impls:?}"
    );
    assert!(
        !md_impls
            .iter()
            .any(|i| i.trait_name.as_deref() == Some("derive")
                || i.signature.contains("impl derive")),
        "must never emit literal `\"derive\"` trait: {md_impls:?}"
    );

    // 3. Owned `OwnedOnly` MUST NOT falsely match `impl<T> RefOnlyTrait for &T`!
    let owned_impls = engine.find_impls("OwnedOnly", ImplFilter::ForType, 50);
    assert!(
        !owned_impls
            .iter()
            .any(|i| i.trait_name.as_deref() == Some("RefOnlyTrait")),
        "owned struct must NOT match `impl<T> RefOnlyTrait for &T`: {owned_impls:?}"
    );

    // 4. `if let` binding does NOT leak into `else`: hover on `tag` in `else` must show `u32`, NOT `&str`!
    let else_tag_hov = engine
        .hover_at_offset(&lib_path, byte_of_sub(lib_src, "let _ = tag;", "tag"), None)
        .unwrap()
        .expect("hover on tag in else");
    assert!(
        else_tag_hov.def.signature.contains("u32"),
        "`tag` in else branch must be outer `u32`, not leaked `&str`: {:?}",
        else_tag_hov.def
    );

    // 5. Hover on local `c` inside function-body macro `assert_eq!(c, 42)`!
    let macro_c_hov = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "assert_eq!(c, 42)", "c"),
            None,
        )
        .unwrap()
        .expect("hover on local `c` inside assert_eq!");
    assert_eq!(macro_c_hov.def.kind, "local");
    assert!(
        macro_c_hov.def.signature.contains("u32"),
        "expected `let c: u32` inside macro hover, got: {:?}",
        macro_c_hov.def
    );

    // 6. 1-line recursive `fn fib` MUST include recursive call `fib(n - 1)` in `find_refs`!
    let fib_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "pub fn fib(", "fib"),
            None,
            50,
        )
        .unwrap();
    assert_eq!(
        fib_refs.hits.len(),
        1,
        "1-line recursive fn must report its recursive self-call: {:?}",
        fib_refs.hits
    );

    // 7. `documentHighlight` on `pub fn u()` must highlight `u`, NOT `'u'` inside `pub`!
    let pub_u_off = byte_of_sub(lib_src, "pub fn u()", "u()");
    let u_hl = engine
        .document_highlights_at_offset(&lib_path, pub_u_off, None)
        .unwrap();
    assert_eq!(
        u_hl.len(),
        2,
        "expected decl + call highlights for `u`: {u_hl:?}"
    );
    let pub_u_byte = lib_src.find("pub fn u()").unwrap() as u32 + 1; // `'u'` inside `"pub"`
    assert!(
        u_hl.iter().all(|h| h.byte_start != pub_u_byte),
        "documentHighlight matched `'u'` inside `pub` keyword!: {u_hl:?}"
    );

    // 8. Unsaved `DirtyOverlay` glob import `use crate::glob_src::*;` resolves immediately!
    let unsaved = format!(
        "use crate::glob_src::*;\npub fn live_glob(g: GlobTarget) -> GlobTarget {{ g }}\n{lib_src}"
    );
    let mut ov = DirtyOverlay::new();
    let of = engine
        .parse_overlay_file(&lib_path, Arc::from(unsaved.as_str()))
        .unwrap();
    ov.insert(of);
    let glob_defs = engine
        .goto_def_with_overlay(
            &lib_path,
            byte_of_sub(&unsaved, "g: GlobTarget", "GlobTarget"),
            Some(&unsaved),
            Some(&ov),
        )
        .unwrap();
    assert_eq!(glob_defs[0].name, "GlobTarget");
}

#[test]
fn real_proc_macro_dylib_out_dir_submodule_and_impl_macro_rules_e2e() {
    let tmp = TempWs::new("pm-e2e");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("my_macros/src")).unwrap();
    fs::create_dir_all(ws.join("app/src")).unwrap();

    // Copy workspace `rust-toolchain.toml` if present so `cargo build` & `proc-macro-srv` share identical ABI.
    let rsym_toolchain =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../rust-toolchain.toml");
    if rsym_toolchain.is_file() {
        let _ = fs::copy(&rsym_toolchain, ws.join("rust-toolchain.toml"));
    }

    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"my_macros\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("my_macros/Cargo.toml"),
        "[package]\nname = \"my_macros\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[lib]\nproc-macro = true\n",
    )
    .unwrap();
    fs::write(
        ws.join("my_macros/src/lib.rs"),
        r#"
extern crate proc_macro;
use proc_macro::TokenStream;

#[proc_macro_derive(MyDerive, attributes(my_tag))]
pub fn my_derive(input: TokenStream) -> TokenStream {
    let s = input.to_string();
    let extra = if s.contains("my_tag") {
        "impl DerivedStruct { pub fn from_my_tag(&self) -> u32 { 42 } }"
    } else {
        "impl DerivedStruct { pub fn missing_tag(&self) -> u32 { 0 } }"
    };
    extra.parse().unwrap()
}

#[proc_macro_attribute]
pub fn my_attr(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let mut s = item.to_string();
    s.push_str(" pub fn attr_generated_helper() -> u32 { 7 }");
    s.parse().unwrap()
}

#[proc_macro_attribute]
pub fn test(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let mut s = item.to_string();
    s.push_str(" pub fn custom_test_generated() -> bool { true }");
    s.parse().unwrap()
}

#[proc_macro]
pub fn make_item(input: TokenStream) -> TokenStream {
    let name = input.to_string().trim().to_string();
    format!("pub struct {name} {{ pub value: i64 }}").parse().unwrap()
}
"#,
    )
    .unwrap();

    fs::write(
        ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nmy_macros = { path = \"../my_macros\" }\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/build.rs"),
        r#"
use std::{env, fs, path::Path};
fn main() {
    let out = env::var("OUT_DIR").unwrap();
    fs::write(Path::new(&out).join("sub_gen.rs"), "pub struct SubOutDirItem { pub id: u64 }\n").unwrap();
}
"#,
    )
    .unwrap();
    fs::write(
        ws.join("app/src/sub.rs"),
        "include!(concat!(env!(\"OUT_DIR\"), \"/sub_gen.rs\"));\n",
    )
    .unwrap();
    let app_lib = r#"
pub mod sub;
use my_macros::{MyDerive, my_attr, make_item};

#[derive(MyDerive)]
#[my_tag(enabled)]
pub struct DerivedStruct {
    pub x: u32,
}

#[my_attr]
pub fn base_fn(_: u32) -> u32 { 1 }

#[my_macros::test]
pub fn my_test_fn() {}

make_item! { BangGenerated }

macro_rules! gen_method {
    ($name:ident) => {
        pub fn $name(&self) -> u32 { 99 }
    };
}

pub struct Widget;
impl Widget {
    gen_method!(macro_method);
}

pub fn exercise(d: DerivedStruct, w: Widget, b: BangGenerated, s: sub::SubOutDirItem) -> u64 {
    let _ = d.from_my_tag();
    let _ = attr_generated_helper();
    let _ = custom_test_generated();
    let _ = w.macro_method();
    b.value as u64 + s.id
}
"#;
    let app_lib_path = ws.join("app/src/lib.rs");
    fs::write(&app_lib_path, app_lib).unwrap();

    // Compile the fixture workspace so the real proc-macro dylib and OUT_DIR exist.
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let status = std::process::Command::new(&cargo)
        .arg("build")
        .current_dir(&ws)
        .status()
        .expect("spawn cargo build");
    assert!(status.success(), "fixture cargo build must succeed");

    // Verify workspace trust boundary: with `allow_proc_macros: false` (default), compiled dylibs
    // in `target/` MUST NOT be loaded or expanded!
    let untrusted_world = tmp.0.join("world_untrusted.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: untrusted_world.clone(),
        shards_dir: tmp.0.join("shards_untrusted"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let untrusted_engine = NavEngine::open(&untrusted_world).unwrap();
    assert!(
        untrusted_engine
            .search_symbols("from_my_tag", true, 5)
            .is_empty(),
        "untrusted index (allow_proc_macros=false) must NOT expand proc-macro derive dylibs"
    );
    assert!(
        untrusted_engine
            .search_symbols("attr_generated_helper", true, 5)
            .is_empty(),
        "untrusted index (allow_proc_macros=false) must NOT expand proc-macro attribute dylibs"
    );

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: true,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // 1. Submodule `include!(concat!(env!("OUT_DIR"), "/sub_gen.rs"))` attaches to `crate::sub`!
    let sub_def = engine
        .goto_def_at_offset(
            &app_lib_path,
            byte_of_sub(app_lib, "sub::SubOutDirItem", "SubOutDirItem"),
            None,
        )
        .unwrap();
    assert!(
        !sub_def.is_empty(),
        "SubOutDirItem must resolve from OUT_DIR (CARGO_TARGET_DIR={:?})",
        std::env::var_os("CARGO_TARGET_DIR")
    );
    assert_eq!(sub_def[0].name, "SubOutDirItem");
    assert!(
        sub_def[0].location.file.ends_with("sub_gen.rs"),
        "SubOutDirItem must point to generated sub_gen.rs: {:?}",
        sub_def[0]
    );

    // 2. Bang proc-macro `make_item! { BangGenerated }`
    let bang_def = engine
        .goto_def_at_offset(
            &app_lib_path,
            byte_of_sub(app_lib, "b: BangGenerated", "BangGenerated"),
            None,
        )
        .unwrap();
    assert!(
        !bang_def.is_empty(),
        "BangGenerated must resolve from proc-macro dylib (CARGO_TARGET_DIR={:?})",
        std::env::var_os("CARGO_TARGET_DIR")
    );
    assert_eq!(bang_def[0].name, "BangGenerated");

    // 3. CustomDerive with helper attribute `#[my_tag(enabled)]`
    let drv_def = engine
        .goto_def_at_offset(
            &app_lib_path,
            byte_of_sub(app_lib, "d.from_my_tag()", "from_my_tag"),
            None,
        )
        .unwrap();
    assert!(
        !drv_def.is_empty(),
        "from_my_tag must resolve from CustomDerive proc-macro dylib"
    );
    assert_eq!(drv_def[0].name, "from_my_tag");

    // 4. Attribute proc-macro on `fn base_fn(_: u32)` (verifies UNDERSCORE token bridge) + no dup `base_fn`!
    let attr_def = engine
        .goto_def_at_offset(
            &app_lib_path,
            byte_of_sub(app_lib, "attr_generated_helper()", "attr_generated_helper"),
            None,
        )
        .unwrap();
    assert!(
        !attr_def.is_empty(),
        "attr_generated_helper must resolve from attribute proc-macro dylib"
    );
    assert_eq!(attr_def[0].name, "attr_generated_helper");
    let base_syms: Vec<_> = engine
        .search_symbols("base_fn", false, 20)
        .into_iter()
        .filter(|s| s.name == "base_fn")
        .collect();
    assert_eq!(
        base_syms.len(),
        1,
        "attribute proc-macro must NOT duplicate base_fn: {base_syms:?}"
    );

    // 5. Qualified attribute proc-macro `#[my_macros::test]` (not eaten by builtin `#[test]` filter!)
    let qual_def = engine
        .goto_def_at_offset(
            &app_lib_path,
            byte_of_sub(app_lib, "custom_test_generated()", "custom_test_generated"),
            None,
        )
        .unwrap();
    assert_eq!(qual_def[0].name, "custom_test_generated");

    // 6. `macro_rules!` inside `impl Widget` attaches method to `Widget`!
    let impl_mac = engine
        .goto_def_at_offset(
            &app_lib_path,
            byte_of_sub(app_lib, "w.macro_method()", "macro_method"),
            None,
        )
        .unwrap();
    assert_eq!(impl_mac[0].name, "macro_method");
}

#[test]
fn extern_crate_impl_trait_def_closure_hover_and_arity_refs() {
    let tmp = TempWs::new("r2-parity");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("orig_solver/src")).unwrap();
    fs::create_dir_all(ws.join("app/src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"orig_solver\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("orig_solver/Cargo.toml"),
        "[package]\nname = \"orig_solver\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(ws.join("orig_solver/src/lib.rs"), "pub mod delegate;\n").unwrap();
    let delegate_src = r#"pub trait SolverDelegate {
    type Interner;
    fn cx(&self) -> Self::Interner;
}
"#;
    fs::write(ws.join("orig_solver/src/delegate.rs"), delegate_src).unwrap();

    fs::write(
        ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\norig_solver = { path = \"../orig_solver\" }\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/src/lib.rs"),
        r#"extern crate orig_solver as solver_alias;
extern crate self as app_self_alias;

pub mod sub;
"#,
    )
    .unwrap();

    let sub_src = r#"use solver_alias::delegate::SolverDelegate;

pub struct Db;
pub struct Clause;
pub struct Ctx(pub Db);

impl SolverDelegate for Ctx {
    type Interner = Db;

    fn cx(&self) -> Self::Interner {
        Db
    }
}

pub struct FileState;
impl FileState {
    pub fn exists(&self) -> bool {
        true
    }
}

pub struct Vfs;
impl Vfs {
    pub fn exists(&self, _id: u32) -> bool {
        true
    }
}

pub fn fold_clause(c: Clause) -> Clause {
    c
}

pub fn probe_all(c: Clause, fs: FileState, vfs: Vfs) -> (Clause, bool, bool) {
    let replace_opaques_in = |clause: Clause| {
        fold_clause(clause)
    };
    let unit_fn = |x: u32| {
        let _ = x;
    };
    let explicit_fn = |a: i32, b: bool| -> u64 {
        if b { a as u64 } else { 0 }
    };
    unit_fn(1);
    let _n = explicit_fn(2, true);
    let predicate = replace_opaques_in(c);
    (predicate, fs.exists(), vfs.exists(7))
}
"#;
    let sub_path = ws.join("app/src/sub.rs");
    fs::write(&sub_path, sub_src).unwrap();

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // 1. Crate-root `extern crate orig_solver as solver_alias;` resolves cleanly in submodules!
    let crate_seg = engine
        .goto_def_at_offset(
            &sub_path,
            byte_of_sub(
                sub_src,
                "use solver_alias::delegate::SolverDelegate;",
                "solver_alias",
            ),
            None,
        )
        .unwrap();
    assert_eq!(
        crate_seg.len(),
        1,
        "extern crate alias must resolve to orig_solver root: {crate_seg:?}"
    );
    assert_eq!(crate_seg[0].crate_name, "orig_solver");

    let mod_seg = engine
        .goto_def_at_offset(
            &sub_path,
            byte_of_sub(
                sub_src,
                "use solver_alias::delegate::SolverDelegate;",
                "delegate",
            ),
            None,
        )
        .unwrap();
    assert_eq!(
        mod_seg.len(),
        1,
        "delegate segment must resolve uniquely: {mod_seg:?}"
    );
    assert_eq!(mod_seg[0].name, "delegate");
    assert_eq!(mod_seg[0].crate_name, "orig_solver");

    // 2. `goto_def` on `fn cx` and `type Interner` inside `impl SolverDelegate for Ctx` jumps
    //    directly to `orig_solver/src/delegate.rs` (matching `rust-analyzer`!).
    let cx_def = engine
        .goto_def_at_offset(&sub_path, byte_of_sub(sub_src, "fn cx(&self)", "cx"), None)
        .unwrap();
    assert_eq!(
        cx_def.len(),
        1,
        "impl Trait method def must jump to trait method: {cx_def:?}"
    );
    assert_eq!(cx_def[0].crate_name, "orig_solver");
    assert!(cx_def[0].location.file.ends_with("delegate.rs"));
    assert_eq!(cx_def[0].location.line, 3);

    let assoc_def = engine
        .goto_def_at_offset(
            &sub_path,
            byte_of_sub(sub_src, "type Interner = Db;", "Interner"),
            None,
        )
        .unwrap();
    assert_eq!(
        assoc_def.len(),
        1,
        "impl Trait assoc type def must jump to trait assoc type: {assoc_def:?}"
    );
    assert_eq!(assoc_def[0].crate_name, "orig_solver");
    assert!(assoc_def[0].location.file.ends_with("delegate.rs"));
    assert_eq!(assoc_def[0].location.line, 2);

    // 3. Closure local hover displays full closure signature (`impl Fn(...) -> ...`), BOTH on the
    //    declaration site AND on the invocation site, and invoking the closure yields its return type!
    let closure_decl_hov = engine
        .hover_at_offset(
            &sub_path,
            byte_of_sub(
                sub_src,
                "let replace_opaques_in = |clause: Clause|",
                "replace_opaques_in",
            ),
            None,
        )
        .unwrap()
        .expect("hover on closure decl");
    assert_eq!(
        closure_decl_hov.def.signature,
        "let replace_opaques_in: impl Fn(Clause) -> Clause"
    );

    let closure_call_hov = engine
        .hover_at_offset(
            &sub_path,
            byte_of_sub(
                sub_src,
                "let predicate = replace_opaques_in(c);",
                "replace_opaques_in",
            ),
            None,
        )
        .unwrap()
        .expect("hover on closure call");
    assert_eq!(
        closure_call_hov.def.signature,
        "let replace_opaques_in: impl Fn(Clause) -> Clause"
    );

    let pred_hov = engine
        .hover_at_offset(
            &sub_path,
            byte_of_sub(
                sub_src,
                "let predicate = replace_opaques_in(c);",
                "predicate",
            ),
            None,
        )
        .unwrap()
        .expect("hover on closure call result");
    assert_eq!(pred_hov.def.signature, "let predicate: Clause");

    let unit_hov = engine
        .hover_at_offset(
            &sub_path,
            byte_of_sub(sub_src, "unit_fn(1);", "unit_fn"),
            None,
        )
        .unwrap()
        .expect("hover on unit closure");
    assert_eq!(unit_hov.def.signature, "let unit_fn: impl Fn(u32)");

    let exp_hov = engine
        .hover_at_offset(
            &sub_path,
            byte_of_sub(sub_src, "explicit_fn(2, true);", "explicit_fn"),
            None,
        )
        .unwrap()
        .expect("hover on explicit-ret closure");
    assert_eq!(
        exp_hov.def.signature,
        "let explicit_fn: impl Fn(i32, bool) -> u64"
    );

    // 4. Exact method arity pre-filtering in `find_refs`: `FileState::exists(&self)` (0 args)
    //    matches ONLY `fs.exists()`, NEVER `vfs.exists(7)` (1 arg)!
    let fs_exists_refs = engine
        .find_refs_at_offset(
            &sub_path,
            byte_of_sub(sub_src, "pub fn exists(&self) -> bool", "exists"),
            None,
            20,
        )
        .unwrap();
    assert_eq!(
        fs_exists_refs.hits.len(),
        1,
        "expected only fs.exists(): {:?}",
        fs_exists_refs.hits
    );
    assert!(fs_exists_refs.hits[0].snippet.contains("fs.exists()"));

    let vfs_exists_refs = engine
        .find_refs_at_offset(
            &sub_path,
            byte_of_sub(sub_src, "pub fn exists(&self, _id: u32) -> bool", "exists"),
            None,
            20,
        )
        .unwrap();
    assert_eq!(
        vfs_exists_refs.hits.len(),
        1,
        "expected only vfs.exists(7): {:?}",
        vfs_exists_refs.hits
    );
    assert!(vfs_exists_refs.hits[0].snippet.contains("vfs.exists(7)"));
}

#[test]
#[ignore = "requires pre-cached serde/thiserror/tokio in local cargo registry"]
fn real_ecosystem_proc_macros_serde_thiserror_tokio_e2e() {
    let tmp = TempWs::new("eco-pm");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();

    let rsym_toolchain =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../rust-toolchain.toml");
    if rsym_toolchain.is_file() {
        let _ = fs::copy(&rsym_toolchain, ws.join("rust-toolchain.toml"));
    }

    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "eco_pm_e2e"
version = "0.1.0"
edition = "2024"

[dependencies]
serde = { version = "1", features = ["derive"] }
thiserror = "2"
tokio = { version = "1", features = ["macros", "rt"] }
"#,
    )
    .unwrap();

    let main_src = r#"use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EcoUserPayload {
    pub user_id: u64,
    #[serde(default)]
    pub r#type: String,
}

#[derive(Debug, Error)]
pub enum EcoAppError {
    #[error("io failure: {0}")]
    Io(#[from] std::io::Error),
    #[error("bad \"user\" {id}")]
    InvalidUser { id: u64 },
}

#[derive(Debug, Error)]
#[error("struct err: {msg}")]
pub struct EcoStructError {
    pub msg: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct EcoGenericPayload<T> {
    pub item: T,
}

#[derive(Debug, Error)]
#[error("wrapped: {0}")]
pub struct EcoGenericErr<T: std::fmt::Display>(pub T);

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), EcoAppError> {
    let p = EcoUserPayload { user_id: 1, r#type: "admin".to_owned() };
    let _ = format!("{p:?}");
    Ok(())
}

#[tokio::test]
async fn eco_async_test() {
    let _ = EcoStructError { msg: "ok".to_owned() };
}
"#;
    let main_path = ws.join("src/main.rs");
    fs::write(&main_path, main_src).unwrap();

    // Compile strictly offline using locally cached ecosystem proc-macro crates.
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let out = std::process::Command::new(&cargo)
        .args(["build", "--offline"])
        .current_dir(&ws)
        .output()
        .expect("spawn offline cargo build");
    assert!(
        out.status.success(),
        "offline cargo build of serde+thiserror+tokio failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: true,
        ..Default::default()
    })
    .expect("index real ecosystem proc-macro workspace");

    // Verify 0 lingering child `rust-analyzer-proc-macro-srv` processes owned by this test process!
    #[cfg(unix)]
    {
        let pg = std::process::Command::new("pgrep")
            .args([
                "-P",
                &std::process::id().to_string(),
                "-f",
                "proc-macro-srv",
            ])
            .output();
        if let Ok(pg) = pg {
            assert!(
                pg.stdout.is_empty(),
                "lingering proc-macro-srv child process found: {}",
                String::from_utf8_lossy(&pg.stdout)
            );
        }
    }

    let engine = NavEngine::open(&world).expect("open ecosystem world");

    // 1. Real `serde_derive` live expansion: `Serialize` & `Deserialize` impls + nested `serialize`/`deserialize` methods!
    let payload_impls = engine.find_impls("EcoUserPayload", ImplFilter::ForType, 50);
    assert!(
        payload_impls
            .iter()
            .any(|i| i.signature.contains("Serialize for EcoUserPayload")),
        "expected live serde_derive `impl _serde::Serialize for EcoUserPayload`, got: {payload_impls:?}"
    );
    assert!(
        payload_impls
            .iter()
            .any(|i| i.signature.contains("Deserialize") && i.signature.contains("EcoUserPayload")),
        "expected live serde_derive `impl Deserialize for EcoUserPayload`, got: {payload_impls:?}"
    );
    let ser_syms: Vec<_> = engine
        .search_symbols("serialize", false, 200)
        .into_iter()
        .filter(|s| s.crate_name == "eco_pm_e2e" && s.name == "serialize")
        .collect();
    assert!(
        !ser_syms.is_empty(),
        "serde_derive `const _: () = {{ impl Serialize {{ fn serialize }} }}` must extract fn serialize!"
    );
    let de_syms: Vec<_> = engine
        .search_symbols("deserialize", false, 200)
        .into_iter()
        .filter(|s| s.crate_name == "eco_pm_e2e" && s.name == "deserialize")
        .collect();
    assert!(
        !de_syms.is_empty(),
        "serde_derive `const _: () = {{ impl Deserialize {{ fn deserialize }} }}` must extract fn deserialize!"
    );

    // 2. Real `thiserror-impl` live expansion: `From<std::io::Error>` (only possible via live proc-macro,
    //    NOT L1 cold-start!), `Display`, `Error`, clean `impl ::core::` spacing, and `source`/`from` methods!
    let err_impls = engine.find_impls("EcoAppError", ImplFilter::ForType, 50);
    assert!(
        err_impls.iter().any(|i| i
            .signature
            .contains("impl ::core::convert::From<std::io::Error> for EcoAppError")),
        "expected cleanly spaced live thiserror `impl ::core::convert::From<std::io::Error> for EcoAppError`, got: {err_impls:?}"
    );
    assert!(
        err_impls.iter().any(|i| i
            .signature
            .contains("impl ::core::fmt::Display for EcoAppError")),
        "expected cleanly spaced live thiserror `impl ::core::fmt::Display for EcoAppError`, got: {err_impls:?}"
    );
    assert!(
        err_impls.iter().any(|i| i
            .trait_name
            .as_deref()
            .is_some_and(|t| t == "Error" || t.ends_with("::Error"))),
        "expected live thiserror Error impl for EcoAppError, got: {err_impls:?}"
    );
    let from_trait_impls = engine.find_impls("From", ImplFilter::ForTrait, 500);
    assert!(
        from_trait_impls
            .iter()
            .any(|i| i.self_type == "EcoAppError"),
        "expected `From` trait lookup to include live thiserror `impl From<std::io::Error> for EcoAppError`"
    );
    let ser_trait_impls = engine.find_impls("Serialize", ImplFilter::ForTrait, 500);
    assert!(
        ser_trait_impls
            .iter()
            .any(|i| i.self_type == "EcoUserPayload"),
        "expected `Serialize` trait lookup to include live serde_derive `impl Serialize for EcoUserPayload`"
    );
    let struct_err_impls = engine.find_impls("EcoStructError", ImplFilter::ForType, 50);
    assert!(
        struct_err_impls.iter().any(|i| i
            .signature
            .contains("impl ::core::fmt::Display for EcoStructError")),
        "expected live thiserror Display impl for EcoStructError, got: {struct_err_impls:?}"
    );
    let source_syms: Vec<_> = engine
        .search_symbols("source", false, 200)
        .into_iter()
        .filter(|s| s.crate_name == "eco_pm_e2e" && s.name == "source")
        .collect();
    assert!(
        !source_syms.is_empty(),
        "thiserror must generate `fn source(&self)` for EcoAppError!"
    );

    // 3. Real `tokio-macros` live expansion: `#[tokio::main]` and `#[tokio::test]` expand cleanly
    //    without panics or duplicating `fn main` / `fn eco_async_test`!
    let main_syms: Vec<_> = engine
        .search_symbols("main", false, 50)
        .into_iter()
        .filter(|s| s.crate_name == "eco_pm_e2e" && s.name == "main")
        .collect();
    assert_eq!(
        main_syms.len(),
        1,
        "tokio::main must not duplicate `fn main`: {main_syms:?}"
    );
    let test_syms: Vec<_> = engine
        .search_symbols("eco_async_test", false, 50)
        .into_iter()
        .filter(|s| s.crate_name == "eco_pm_e2e" && s.name == "eco_async_test")
        .collect();
    assert_eq!(
        test_syms.len(),
        1,
        "tokio::test must not duplicate `fn eco_async_test`: {test_syms:?}"
    );

    // 4. Generic `serde_derive` + `thiserror` expansions produce clean valid Rust syntax (zero `:::` corruption!).
    let gen_err_impls = engine.find_impls("EcoGenericErr", ImplFilter::ForType, 50);
    assert!(
        gen_err_impls.iter().all(|i| !i.signature.contains(":::")),
        "generic thiserror impl signatures must never contain `:::`: {gen_err_impls:?}"
    );
    assert!(
        gen_err_impls.iter().any(|i| {
            i.signature
                .contains("> ::core::fmt::Display for EcoGenericErr<T>")
                && i.signature.contains("where T: ::core::fmt::Display")
        }),
        "expected cleanly spaced generic Display impl with valid where clause, got: {gen_err_impls:?}"
    );
    let gen_payload_impls = engine.find_impls("EcoGenericPayload", ImplFilter::ForType, 50);
    assert!(
        gen_payload_impls
            .iter()
            .any(|i| i.signature.contains("Serialize for EcoGenericPayload<T>")),
        "expected generic serde Serialize impl, got: {gen_payload_impls:?}"
    );
}

#[test]
fn fn_ptr_destructuring_arity_closures_and_async_closures() {
    let tmp = TempWs::new("r2-rev");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"r2_rev\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();

    let lib_src = r#"pub struct Clause {
    pub id: u32,
}
impl Clause {
    pub fn normalize(&self) -> u64 {
        self.id as u64
    }
}

pub struct InPair {
    pub a: u32,
    pub b: u32,
}

pub struct Dispatcher;
impl Dispatcher {
    pub fn on_sync<R>(&mut self, f: fn(&mut Dispatcher, R) -> u64) -> u64 {
        let _ = f;
        0
    }

    pub fn resolve_destruct(&self, InPair { a, b }: InPair, offset: u32) -> u32 {
        a + b + offset
    }

    pub fn takes_never(&self, _x: !) -> u32 {
        0
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn huge_truncated_sig(
        &self,
        _param_one_very_long_name_for_truncation: Option<(u64, u64, u64, u64)>,
        _param_two_very_long_name_for_truncation: Option<(u64, u64, u64, u64)>,
        _param_three_very_long_name_for_truncation: Option<(u64, u64, u64, u64)>,
        _param_four_very_long_name_for_truncation: Option<(u64, u64, u64, u64)>,
        _param_five_very_long_name_for_truncation: Option<(u64, u64, u64, u64)>,
        _param_six_very_long_name_for_truncation: Option<(u64, u64, u64, u64)>,
        _param_seven_very_long_name_for_truncation: Option<(u64, u64, u64, u64)>,
    ) -> u32 {
        7
    }
}

pub fn apply_impl_fn(c: Clause, f: impl Fn(Clause) -> u64) -> u64 {
    f(c)
}

pub fn apply_fn_ptr(c: Clause, f: fn(Clause) -> u64) -> u64 {
    f(c)
}

pub fn apply_generic_impl_fn<R>(c: Clause, f: impl Fn(Clause) -> R) -> R {
    f(c)
}

fn handler(_d: &mut Dispatcher, _x: fn(i32) -> i32) -> u64 {
    1
}

pub fn exercise(d: &mut Dispatcher, c: Clause) {
    let _ = d.on_sync::<fn(i32) -> i32>(handler);
    let _ = d.resolve_destruct(InPair { a: 1, b: 2 }, 3);
    let _ = d.huge_truncated_sig(None, None, None, None, None, None, None);

    let r1 = apply_impl_fn(c, |x| x.normalize());
    let r2 = apply_fn_ptr(Clause { id: 1 }, |y| y.normalize());
    let r3 = apply_generic_impl_fn(Clause { id: 2 }, |z| z.normalize());

    let ret_closure = |k: Clause| {
        if k.id > 0 {
            return k.normalize();
        }
        return 0u64;
    };
    let r4 = ret_closure(Clause { id: 3 });

    let outer = |a: Clause| {
        let inner = || a.normalize();
        inner()
    };
    let r5 = outer(Clause { id: 4 });

    let async_cl = async |m: Clause| m.normalize();
    let _ = (r1, r2, r3, r4, r5, async_cl);
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // 1. `find_refs` on method with `fn(...)` pointer param + turbofish `::<fn(i32) -> i32>`!
    let on_sync_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "pub fn on_sync<R>", "on_sync"),
            None,
            20,
        )
        .unwrap();
    assert_eq!(
        on_sync_refs.hits.len(),
        1,
        "on_sync with fn-ptr param must find call: {:?}",
        on_sync_refs.hits
    );

    // 2. `find_refs` on method with struct-destructuring param `InPair { a, b }: InPair`!
    let destruct_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "pub fn resolve_destruct(", "resolve_destruct"),
            None,
            20,
        )
        .unwrap();
    assert_eq!(
        destruct_refs.hits.len(),
        1,
        "struct-destructuring param must find call: {:?}",
        destruct_refs.hits
    );

    // 3. `find_refs` on `pub(crate)` method with >512-byte truncated parameter signature!
    let huge_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(
                lib_src,
                "pub(crate) fn huge_truncated_sig(",
                "huge_truncated_sig",
            ),
            None,
            20,
        )
        .unwrap();
    assert_eq!(
        huge_refs.hits.len(),
        1,
        "truncated >512B sig method must find call: {:?}",
        huge_refs.hits
    );

    // 4. Inline `impl Fn(Clause) -> u64`, `fn(Clause) -> u64`, and generic `impl Fn(Clause) -> R` closure params + return unification!
    let hx = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "|x| x.normalize()", "x.normalize"),
            None,
        )
        .unwrap()
        .expect("hover x");
    assert_eq!(hx.def.signature, "x: Clause");

    let hy = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "|y| y.normalize()", "y.normalize"),
            None,
        )
        .unwrap()
        .expect("hover y");
    assert_eq!(hy.def.signature, "y: Clause");

    let hz = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "|z| z.normalize()", "z.normalize"),
            None,
        )
        .unwrap()
        .expect("hover z");
    assert_eq!(hz.def.signature, "z: Clause");

    let hr3 = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let r3 = apply_generic_impl_fn", "r3"),
            None,
        )
        .unwrap()
        .expect("hover r3");
    assert_eq!(hr3.def.signature, "let r3: u64");

    // 5. Closure with explicit `return` statements: both declaration AND later call site (`r4`) infer `u64`!
    let hret = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let ret_closure =", "ret_closure"),
            None,
        )
        .unwrap()
        .expect("hover ret_closure");
    assert_eq!(
        hret.def.signature,
        "let ret_closure: impl Fn(Clause) -> u64"
    );

    let hr4 = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let r4 = ret_closure", "r4"),
            None,
        )
        .unwrap()
        .expect("hover r4");
    assert_eq!(hr4.def.signature, "let r4: u64");

    // 6. Nested closure capturing outer closure var + Rust 2024 `async |...|` closure!
    let hr5 = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let r5 = outer", "r5"),
            None,
        )
        .unwrap()
        .expect("hover r5");
    assert_eq!(hr5.def.signature, "let r5: u64");

    let hasync = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let async_cl =", "async_cl"),
            None,
        )
        .unwrap()
        .expect("hover async_cl");
    assert_eq!(
        hasync.def.signature,
        "let async_cl: impl AsyncFn(Clause) -> u64"
    );
}

#[test]
fn refs_probe_solver_overlay_and_impls_correctness() {
    let tmp = TempWs::new("p0-correct");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"p0_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();

    let lib_src = r#"
pub mod caller;
pub mod actions;
pub mod mod_a;
pub mod mod_b;

pub struct SigTarget;
pub struct SigRet;

pub struct OrigStruct;
impl OrigStruct {
    pub fn build() -> Self { Self }
    pub fn static_only() -> u32 { 1 }
    pub fn take_closure(&self, f: impl Fn(u32, u32) -> u32) -> u32 { f(1, 2) }
}

pub struct OtherStruct;
impl OtherStruct {
    pub fn build() -> Self { Self }
}

pub trait Speak {
    fn speak(&self) -> u32;
}
pub struct Cat;
pub struct Dog;
impl Speak for Cat {
    fn speak(&self) -> u32 { 1 }
}
impl Speak for Dog {
    fn speak(&self) -> u32 { 2 }
}

pub struct Wrap<T>(pub T);
impl Wrap<u8> {
    pub fn only_for_u8(&self) -> u8 { self.0 }
}

pub trait Source {
    type Item;
}
pub struct GoodSrc;
pub struct BadSrc;
impl Source for GoodSrc {
    type Item = u32;
}
impl Source for BadSrc {
    type Item = bool;
}
pub trait NeedsU32Item {
    fn mark(&self) -> u32;
}
impl<T: Source<Item = u32>> NeedsU32Item for T {
    fn mark(&self) -> u32 { 9 }
}

pub fn worker(x: u32) -> u32 { x + 1 }

pub fn test_local_probes(o: OrigStruct, w16: Wrap<u16>, g: GoodSrc, b: BadSrc) {
    let _ = o.static_only();
    let _ = w16.only_for_u8();
    let _ = g.mark();
    let _ = b.mark();
    let _ = o.take_closure(|x, y| x + y);
}
"#;

    let actions_src = r#"
pub trait Execute {
    fn execute(&self) -> u32;
}
pub struct Job;
impl Execute for Job {
    fn execute(&self) -> u32 { 42 }
}
"#;

    let caller_src = r#"
use crate::{Cat, Dog, OrigStruct as AliasS, OtherStruct, SigRet, SigTarget, Speak, worker};

// Reference to `SigTarget` and `SigRet` ONLY inside a fn signature (body does NOT mention them!).
pub fn sig_only_fn(_x: SigTarget) -> SigRet {
    loop {}
}

pub fn call_aliased() {
    let _ = AliasS::build();
    let _ = OtherStruct::build();
}

pub fn call_qualified_bound<T: crate::actions::Execute>(x: T) -> u32 {
    x.execute()
}

pub fn call_job_directly(j: crate::actions::Job) -> u32 {
    use crate::actions::Execute;
    j.execute()
}

pub fn call_animals(c: Cat, d: Dog) -> u32 {
    c.speak() + d.speak()
}

pub fn call_or_ref_worker() -> u32 {
    let cb: fn(u32) -> u32 = worker;
    let _ = cb;
    worker(7)
}

pub fn only_ref_worker() -> fn(u32) -> u32 {
    worker
}
"#;

    let mod_a_src = r#"
pub trait DupTrait { fn id(&self) -> u32; }
pub struct DupType;
impl DupTrait for DupType { fn id(&self) -> u32 { 1 } }
impl DupType { pub fn from_a(&self) {} }
"#;

    let mod_b_src = r#"
pub trait DupTrait { fn id(&self) -> u32; }
pub struct DupType;
impl DupTrait for DupType { fn id(&self) -> u32 { 2 } }
impl DupType { pub fn from_b(&self) {} }
"#;

    let lib_path = ws.join("src/lib.rs");
    let actions_path = ws.join("src/actions.rs");
    let caller_path = ws.join("src/caller.rs");
    let mod_a_path = ws.join("src/mod_a.rs");
    let mod_b_path = ws.join("src/mod_b.rs");
    fs::write(&lib_path, lib_src).unwrap();
    fs::write(&actions_path, actions_src).unwrap();
    fs::write(&caller_path, caller_src).unwrap();
    fs::write(&mod_a_path, mod_a_src).unwrap();
    fs::write(&mod_b_path, mod_b_src).unwrap();

    let world = tmp.0.join("rsym").join("world.ridx");
    fs::create_dir_all(world.parent().unwrap()).unwrap();
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("global_shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // 1. Fn-signature-only references in an unopened file (`SigTarget`, `SigRet`) MUST be found!
    let sig_target_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "pub struct SigTarget;", "SigTarget"),
            None,
            50,
        )
        .unwrap();
    assert!(
        sig_target_refs
            .hits
            .iter()
            .any(|h| h.file.ends_with("caller.rs") && h.snippet.contains("sig_only_fn")),
        "fn-signature-only ref in unopened file must be found: {:?}",
        sig_target_refs.hits
    );

    // 2. Trait impl method cross-file references (`impl Execute for Job { fn execute }`) MUST NOT be pruned as private!
    let exec_impl_refs = engine
        .find_refs_at_offset(
            &actions_path,
            byte_of_sub(actions_src, "fn execute(&self) -> u32 { 42 }", "execute"),
            None,
            50,
        )
        .unwrap();
    assert!(
        exec_impl_refs
            .hits
            .iter()
            .any(|h| h.file.ends_with("caller.rs") && h.snippet.contains("j.execute()")),
        "trait impl method cross-file ref must not be pruned as private: {:?}",
        exec_impl_refs.hits
    );

    // 3. Qualified trait bound (`T: crate::actions::Execute`) without `use Execute` MUST be found!
    let exec_trait_refs = engine
        .find_refs_at_offset(
            &actions_path,
            byte_of_sub(actions_src, "fn execute(&self) -> u32;", "execute"),
            None,
            50,
        )
        .unwrap();
    assert!(
        exec_trait_refs
            .hits
            .iter()
            .any(|h| h.file.ends_with("caller.rs") && h.snippet.contains("x.execute()")),
        "qualified trait bound method call without `use Trait` must be found: {:?}",
        exec_trait_refs.hits
    );

    // 4. Aliased static assoc fn (`use OrigStruct as AliasS; AliasS::build()`) MUST be found,
    //    while `OtherStruct::build()` MUST be rejected!
    let build_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "pub fn build() -> Self", "build"),
            None,
            50,
        )
        .unwrap();
    assert!(
        build_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("AliasS::build()")),
        "aliased `AliasS::build()` must be found: {:?}",
        build_refs.hits
    );
    assert!(
        !build_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("OtherStruct::build()")),
        "`OtherStruct::build()` must NOT match `OrigStruct::build`: {:?}",
        build_refs.hits
    );

    // 5. Closure-arg comma `o.take_closure(|x, y| x + y)` MUST NOT be falsely rejected by lexical arity counting!
    let closure_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "pub fn take_closure(", "take_closure"),
            None,
            50,
        )
        .unwrap();
    assert_eq!(
        closure_refs.hits.len(),
        1,
        "closure arg comma must not drop call: {:?}",
        closure_refs.hits
    );

    // 6. Concrete trait impl override `Cat::speak` refs MUST NOT match `d.speak()` (Dog)!
    let cat_speak_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "fn speak(&self) -> u32 { 1 }", "speak"),
            None,
            50,
        )
        .unwrap();
    assert!(
        cat_speak_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("c.speak()")),
        "Cat::speak must find c.speak(): {:?}",
        cat_speak_refs.hits
    );
    assert!(
        cat_speak_refs.hits.len() == 1,
        "Cat::speak must NOT conflate d.speak() (Dog): {:?}",
        cat_speak_refs.hits
    );
    // Whereas `trait Speak { fn speak }` refs MUST find BOTH call sites (`c.speak()`, `d.speak()`)
    // AND both concrete overriding impl method definitions (`Cat::speak`, `Dog::speak`) (1:1 with rust-analyzer)!
    let trait_speak_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "fn speak(&self) -> u32;", "speak"),
            None,
            50,
        )
        .unwrap();
    let call_hits: Vec<_> = trait_speak_refs
        .hits
        .iter()
        .filter(|h| h.context == "method_call")
        .collect();
    let impl_hits: Vec<_> = trait_speak_refs
        .hits
        .iter()
        .filter(|h| h.context == "trait_impl")
        .collect();
    assert_eq!(
        call_hits.len(),
        2,
        "trait Speak::speak must find both c.speak() and d.speak(): {:?}",
        trait_speak_refs.hits
    );
    assert_eq!(
        impl_hits.len(),
        2,
        "trait Speak::speak must include both overriding impl method defs: {:?}",
        trait_speak_refs.hits
    );

    // 7. `incomingCalls` MUST include `call_or_ref_worker` (1 call site `worker(7)`),
    //    and MUST NOT include `only_ref_worker` (function value `worker` without `(`)!
    let worker_calls = engine
        .incoming_calls(
            &lib_path,
            byte_of_sub(lib_src, "pub fn worker(", "worker"),
            50,
        )
        .unwrap();
    assert_eq!(
        worker_calls.len(),
        1,
        "only actual caller should appear in incomingCalls: {worker_calls:?}"
    );
    assert_eq!(worker_calls[0].caller.name, "call_or_ref_worker");
    assert_eq!(
        worker_calls[0].call_sites.len(),
        1,
        "fn-value `let cb = worker;` must not count as call site: {:?}",
        worker_calls[0].call_sites
    );

    // 8. Static assoc fn `o.static_only()` MUST NOT resolve as a `.method()`!
    let static_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "o.static_only()", "static_only"),
            None,
        )
        .unwrap();
    assert!(
        static_defs.is_empty(),
        "static assoc fn without `self` must NOT resolve via `.method()`: {static_defs:?}"
    );

    // 9. `w16.only_for_u8()` on `Wrap<u16>` MUST NOT fall back to `impl Wrap<u8>`!
    let w16_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "w16.only_for_u8()", "only_for_u8"),
            None,
        )
        .unwrap();
    assert!(
        w16_defs.is_empty(),
        "Wrap<u16> must NOT fall back to impl Wrap<u8>: {w16_defs:?}"
    );

    // 10. Associated-type equality bound `T: Source<Item = u32>`: `g.mark()` succeeds, `b.mark()` fails!
    let good_mark = engine
        .goto_def_at_offset(&lib_path, byte_of_sub(lib_src, "g.mark()", "mark"), None)
        .unwrap();
    assert_eq!(
        good_mark.len(),
        1,
        "GoodSrc satisfies Source<Item = u32>: {good_mark:?}"
    );
    let bad_mark = engine
        .goto_def_at_offset(&lib_path, byte_of_sub(lib_src, "b.mark()", "mark"), None)
        .unwrap();
    assert!(
        bad_mark.is_empty(),
        "BadSrc (Item = bool) must NOT satisfy Source<Item = u32>: {bad_mark:?}"
    );

    // 11. `goto_impl` disambiguates same-name traits and structs across `mod_a` vs `mod_b`!
    let dup_trait_a_impls = engine
        .goto_impl_at_offset(
            &mod_a_path,
            byte_of_sub(mod_a_src, "pub trait DupTrait", "DupTrait"),
            None,
            20,
        )
        .unwrap();
    assert_eq!(
        dup_trait_a_impls.len(),
        1,
        "mod_a::DupTrait must not mix mod_b impls: {dup_trait_a_impls:?}"
    );
    assert!(dup_trait_a_impls[0].location.file.ends_with("mod_a.rs"));

    let dup_type_a_impls = engine
        .goto_impl_at_offset(
            &mod_a_path,
            byte_of_sub(mod_a_src, "pub struct DupType;", "DupType"),
            None,
            20,
        )
        .unwrap();
    assert!(
        !dup_type_a_impls.is_empty()
            && dup_type_a_impls
                .iter()
                .all(|i| i.location.file.ends_with("mod_a.rs")),
        "mod_a::DupType must not mix mod_b impls: {dup_type_a_impls:?}"
    );

    // 12. `DirtyOverlay` dense slots NEVER collide when `file_id == 0` and `file_id == 2046` coexist!
    let mut ov = DirtyOverlay::new();
    let f0 = Arc::new(rsym_resolve::OverlayFile::parse(
        PathBuf::from("/fake/f0.rs"),
        0,
        0,
        0,
        "c".to_owned(),
        "crate".to_owned(),
        Arc::from("pub struct Alpha;"),
    ));
    let f2046 = Arc::new(rsym_resolve::OverlayFile::parse(
        PathBuf::from("/fake/f2046.rs"),
        0,
        2046,
        0,
        "c".to_owned(),
        "crate".to_owned(),
        Arc::from("pub struct Beta;"),
    ));
    ov.insert(f0);
    ov.insert(f2046);
    let gid0 = ov.get(0, 0).unwrap().global_def_id(0);
    let gid2046 = ov.get(0, 2046).unwrap().global_def_id(0);
    assert_ne!(
        gid0, gid2046,
        "file_id 0 and 2046 must get distinct dense slots"
    );
    assert_eq!(ov.get_def(gid0).unwrap().1.name, "Alpha");
    assert_eq!(ov.get_def(gid2046).unwrap().1.name, "Beta");
}

#[test]
fn derive_impls_emit_actual_trait_names_and_macro_doc_items_resolve() {
    let tmp = TempWs::new("derive-and-macro-docs");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "derive_doc_test"
version = "0.1.0"
edition = "2021"

[features]
default = ["rt", "serde"]
rt = []
serde = []
disabled = []
"#,
    )
    .unwrap();

    let lib_src = r#"
macro_rules! cfg_rt {
    ($($item:item)*) => {
        $(
            #[cfg(feature = "rt")]
            $item
        )*
    };
}

/// Fake derive inside a doc comment must be ignored: `#[derive(FakeFromDoc)]`
#[derive(Clone, Debug, serde::Serialize)]
#[cfg_attr(feature = "serde", derive(core::fmt::Display, serde::Deserialize))]
#[cfg_attr(feature = "disabled", derive(Hash))]
#[allow(dead_code)]
/// Interleaved doc comment between attributes and struct
pub struct Searcher {
    pub id: u64,
}

#[derive(core::fmt::Debug, CustomDeriveTrait)]
pub struct TupleModel(pub u32);

cfg_rt! {
    /// Spawns a new async task with quotes "hi" and semicolons; { block }.
    #[track_caller]
    pub fn spawn() -> u32 { 1 }

    /**
     * Local task set inside `cfg_rt!` with derives.
     */
    #[derive(Debug, Clone, MacroCustomDerive)]
    pub struct LocalSet {
        pub count: usize,
    }
}

pub fn call_site() -> u32 {
    let _ls = LocalSet { count: 0 };
    spawn()
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // 1. `#[derive(Clone, Debug, serde::Serialize)]` + active `cfg_attr` emits separate real traits, NEVER `"derive"`.
    for filter in [ImplFilter::ForType, ImplFilter::All] {
        let impls = engine.find_impls("Searcher", filter, 50);
        for tr in ["Clone", "Debug", "Serialize", "Display", "Deserialize"] {
            let expected_sig = format!("impl {tr} for Searcher /* derived */");
            assert!(
                impls
                    .iter()
                    .any(|i| i.trait_name.as_deref() == Some(tr) && i.signature == expected_sig),
                "filter={filter:?}: missing `{expected_sig}` in {impls:?}"
            );
        }
        assert!(
            !impls
                .iter()
                .any(|i| i.trait_name.as_deref() == Some("derive")
                    || i.signature.contains("impl derive")),
            "filter={filter:?}: must never emit literal `derive` trait: {impls:?}"
        );
        assert!(
            !impls
                .iter()
                .any(|i| i.trait_name.as_deref() == Some("Hash")),
            "filter={filter:?}: inactive cfg_attr(feature = \"disabled\", derive(Hash)) leaked: {impls:?}"
        );
        assert!(
            !impls
                .iter()
                .any(|i| i.trait_name.as_deref() == Some("FakeFromDoc")),
            "filter={filter:?}: doc-comment text leaked into derives: {impls:?}"
        );
    }

    // 2. Tuple struct with multi-segment `core::fmt::Debug` + custom non-std derive `CustomDeriveTrait`.
    let tuple_impls = engine.find_impls("TupleModel", ImplFilter::ForType, 50);
    for tr in ["Debug", "CustomDeriveTrait"] {
        let expected_sig = format!("impl {tr} for TupleModel /* derived */");
        assert!(
            tuple_impls
                .iter()
                .any(|i| i.trait_name.as_deref() == Some(tr) && i.signature == expected_sig),
            "missing `{expected_sig}` in {tuple_impls:?}"
        );
    }
    assert!(
        !tuple_impls
            .iter()
            .any(|i| i.trait_name.as_deref() == Some("derive")),
        "tuple struct must never emit literal `derive`: {tuple_impls:?}"
    );

    // 3. `cfg_rt!` doc-commented `spawn` and `LocalSet` are indexed and resolvable BOTH at a
    //    call site AND directly on `pub fn spawn` inside `cfg_rt! { ... }` (like `tokio/src/task/spawn.rs:174:12`),
    //    AND `LocalSet`'s macro-nested `#[derive(Debug, Clone, MacroCustomDerive)]` resolves cleanly!
    let spawn_def_inside_macro = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "pub fn spawn()", "spawn"),
            None,
        )
        .unwrap();
    assert!(
        spawn_def_inside_macro.iter().any(|d| d.name == "spawn"),
        "expected goto_def on `pub fn spawn` inside `cfg_rt!` to resolve `spawn`: {spawn_def_inside_macro:?}"
    );
    let spawn_call_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "    spawn()", "spawn"),
            None,
        )
        .unwrap();
    assert!(
        spawn_call_defs.iter().any(|d| d.name == "spawn"),
        "expected goto_def on call site `spawn()` to resolve macro-expanded `pub fn spawn`: {spawn_call_defs:?}"
    );

    let local_set_impls = engine.find_impls("LocalSet", ImplFilter::ForType, 50);
    for tr in ["Debug", "Clone", "MacroCustomDerive"] {
        let expected_sig = format!("impl {tr} for LocalSet /* derived */");
        assert!(
            local_set_impls
                .iter()
                .any(|i| i.trait_name.as_deref() == Some(tr) && i.signature == expected_sig),
            "missing `{expected_sig}` for macro-expanded LocalSet: {local_set_impls:?}"
        );
    }
    assert!(
        !local_set_impls
            .iter()
            .any(|i| i.trait_name.as_deref() == Some("derive")),
        "LocalSet must never emit literal `derive`: {local_set_impls:?}"
    );
}

#[test]
fn const_generic_shift_and_comparison_impls_parse_cleanly() {
    let tmp = TempWs::new("const-generic-angles");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "const_generic_impls"
version = "0.1.0"
edition = "2021"
"#,
    )
    .unwrap();

    let lib_src = r#"
pub trait PageTable<const SIZE: usize> {
    fn size(&self) -> usize;
}

pub trait Guarded<const OK: bool> {}

pub struct ArchX86;
pub struct ArchArm<const M: usize>;

impl<const N: usize> PageTable<{ 1 << 12 }> for ArchX86 {
    fn size(&self) -> usize { 1 << 12 }
}

impl<const N: usize> Guarded<{ N > 0 }> for ArchX86 {}

impl<const N: usize, const M: usize> PageTable<{ 1 << 16 }> for ArchArm<{ N > M }> {
    fn size(&self) -> usize { 1 << 16 }
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // 1. `impls ArchX86` must include both `PageTable<{ 1 << 12 }>` and `Guarded<{ N > 0 }>`.
    let x86_impls = engine.find_impls("ArchX86", ImplFilter::ForType, 20);
    assert!(
        x86_impls.iter().any(|i| !i.is_inherent
            && i.self_type == "ArchX86"
            && i.trait_name
                .as_deref()
                .is_some_and(|t| t.starts_with("PageTable"))),
        "expected PageTable impl for ArchX86, got: {x86_impls:?}"
    );
    assert!(
        x86_impls.iter().any(|i| !i.is_inherent
            && i.self_type == "ArchX86"
            && i.trait_name
                .as_deref()
                .is_some_and(|t| t.starts_with("Guarded"))),
        "expected Guarded<{{ N > 0 }}> impl for ArchX86, got: {x86_impls:?}"
    );

    // 2. `impls PageTable` (ForTrait & All) must report trait impls for `ArchX86` and `ArchArm`,
    //    never misparsed as an inherent impl `"PageTable<{ 1 << 12 }> for ArchX86"`.
    for filter in [ImplFilter::ForTrait, ImplFilter::All] {
        let pt_impls = engine.find_impls("PageTable", filter, 20);
        assert!(
            pt_impls.iter().any(|i| !i.is_inherent
                && i.self_type == "ArchX86"
                && i.trait_name
                    .as_deref()
                    .is_some_and(|t| t.starts_with("PageTable"))),
            "filter={filter:?}: missing PageTable impl for ArchX86: {pt_impls:?}"
        );
        assert!(
            pt_impls.iter().any(|i| !i.is_inherent
                && i.self_type.starts_with("ArchArm")
                && i.trait_name
                    .as_deref()
                    .is_some_and(|t| t.starts_with("PageTable"))),
            "filter={filter:?}: missing PageTable impl for ArchArm: {pt_impls:?}"
        );
        assert!(
            !pt_impls
                .iter()
                .any(|i| i.is_inherent || i.trait_name.is_none() || i.self_type.contains(" for ")),
            "filter={filter:?}: const-generic impl misparsed as inherent: {pt_impls:?}"
        );
    }

    // 3. `impls ArchArm` must also find `PageTable` when `self_ty` itself has `{ N > M }`.
    let arm_impls = engine.find_impls("ArchArm", ImplFilter::ForType, 20);
    assert!(
        arm_impls.iter().any(|i| !i.is_inherent
            && i.self_type.starts_with("ArchArm")
            && i.trait_name
                .as_deref()
                .is_some_and(|t| t.starts_with("PageTable"))),
        "expected PageTable impl for ArchArm<{{ N > M }}>, got: {arm_impls:?}"
    );
}

#[test]
fn clone_impl_with_self_assoc_and_custom_clone_trait_never_panics() {
    let tmp = TempWs::new("clone-self-assoc-no-panic");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"clone_assoc_reg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();

    // Exercises BOTH:
    // 1. Path C (`calls.rs::normalize_assoc_projections`) with `trait_def = Some(Clone)` on a
    //    trait default method returning `Self::MissingAssoc` (would previously synthesize an
    //    associated type on `SolverTraitLangItem::Clone` and panic in `normalizes_to`).
    // 2. Nested `WorldClause::Projection` on `T: Clone<Item = u8>` inside a blanket impl
    //    `where`-bound checked via `prove_trait` (would previously emit an invalid projection
    //    clause on `Clone` and panic inside `prove_trait`).
    let lib_src = r#"
pub trait Base {
    type Item;
}

pub trait Clone: Base {
    fn clone(&self) -> Self;
    fn default_assoc(&self) -> Self::MissingAssoc {
        loop {}
    }
}

pub trait Ext {
    fn ext(&self) -> u32;
}

impl<T: Clone<Item = u8>> Ext for T {
    fn ext(&self) -> u32 { 1 }
}

pub struct Boxed<T>(pub T);

impl<T> Base for Boxed<T> {
    type Item = u8;
}

impl<T> Clone for Boxed<T> {
    fn clone(&self) -> Self { loop {} }
}

pub fn exercise(b: &Boxed<u32>) -> u32 {
    let _m = b.default_assoc();
    b.ext()
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world_path = tmp.0.join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir,
        include_std: false,
        threads: 1,
        allow_proc_macros: false,
        ..Default::default()
    };
    index_workspace(&opts).unwrap();
    let engine = NavEngine::open(&world_path).unwrap();

    let before_panics = rsym_resolve::solver_panic_count();

    let default_assoc_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "b.default_assoc()", "default_assoc"),
            None,
        )
        .expect("goto_def on Clone::default_assoc must succeed");
    assert!(
        default_assoc_defs.iter().any(|d| d.name == "default_assoc"),
        "expected default_assoc def, got: {default_assoc_defs:?}"
    );

    let ext_defs = engine
        .goto_def_at_offset(&lib_path, byte_of_sub(lib_src, "b.ext()", "ext"), None)
        .expect("goto_def on Ext::ext with nested Clone<Item = u8> bound must succeed");
    assert!(
        ext_defs.iter().any(|d| d.name == "ext"),
        "expected ext def, got: {ext_defs:?}"
    );

    let ext_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "fn ext(&self) -> u32;", "ext"),
            None,
            50,
        )
        .expect("refs lookup on Ext::ext must succeed");
    assert!(
        ext_refs.hits.iter().any(|h| h.enclosing_fn == "exercise"),
        "expected Ext::ext reference in exercise, got: {:?}",
        ext_refs.hits
    );
    assert_eq!(
        rsym_resolve::solver_panic_count(),
        before_panics,
        "Path C and nested Clone projection must not trigger solver panic recovery"
    );
}

#[test]
fn custom_target_dir_config_toml_out_dir_and_proc_macro_e2e() {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());

    // Helper: create a workspace with `.cargo/config.toml` `[build] target-dir = custom_target`
    // and a `build.rs` generating `OUT_DIR/gen.rs`.
    let setup_fixture = |tag: &str| {
        let tmp = TempWs::new(tag);
        let ws = tmp.0.join("ws");
        let custom_target = tmp.0.join("external-target");
        fs::create_dir_all(ws.join(".cargo")).unwrap();
        fs::create_dir_all(ws.join("app/src")).unwrap();
        fs::write(
            ws.join(".cargo/config.toml"),
            format!(
                "[build]\ntarget-dir = {:?}\n",
                custom_target.to_string_lossy()
            ),
        )
        .unwrap();
        fs::write(
            ws.join("Cargo.toml"),
            "[workspace]\nmembers = [\"app\"]\nresolver = \"2\"\n",
        )
        .unwrap();
        fs::write(
            ws.join("app/Cargo.toml"),
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(
            ws.join("app/build.rs"),
            r#"
use std::{env, fs, path::PathBuf};
fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    fs::write(out.join("gen.rs"), "pub struct CustomTargetGen { pub v: u32 }\n").unwrap();
}
"#,
        )
        .unwrap();
        let app_lib = "include!(concat!(env!(\"OUT_DIR\"), \"/gen.rs\"));\npub fn use_gen(g: CustomTargetGen) -> u32 { g.v }\n";
        let app_lib_path = ws.join("app/src/lib.rs");
        fs::write(&app_lib_path, app_lib).unwrap();
        (tmp, ws, custom_target, app_lib_path, app_lib)
    };

    let find_gen_rs = |target_dir: &std::path::Path| -> Option<std::path::PathBuf> {
        let build_dir = target_dir.join("debug/build");
        let rd = fs::read_dir(&build_dir).ok()?;
        for entry in rd.flatten() {
            let name = entry.file_name();
            let ns = name.to_string_lossy();
            if ns.starts_with("app-") {
                let candidate = entry.path().join("out/gen.rs");
                if candidate.is_file() {
                    return Some(candidate);
                }
            } else if ns == "app" && entry.path().is_dir() {
                for sub in fs::read_dir(entry.path()).ok()?.flatten() {
                    let candidate = sub.path().join("out/gen.rs");
                    if candidate.is_file() {
                        return Some(candidate);
                    }
                }
            }
        }
        None
    };

    // If an outer `CARGO_TARGET_DIR` is set in the caller's environment, Cargo's documented
    // precedence says `CARGO_TARGET_DIR` overrides `.cargo/config.toml` `[build] target-dir`.
    // 1. Verify that when BOTH `cargo build` and `rsym-index` inherit the same `CARGO_TARGET_DIR`,
    //    `discovered.target_directory` and `OUT_DIR/gen.rs` agree and resolve `CustomTargetGen`
    //    (in a child process with an isolated temp `CARGO_TARGET_DIR` so caller's target dir is
    //    untouched), AND
    // 2. Re-exec this exact test in a clean child process with `CARGO_TARGET_DIR` unset to verify
    //    `.cargo/config.toml` `[build] target-dir` end-to-end without mutating process env.
    if std::env::var_os("CARGO_TARGET_DIR").is_some()
        && std::env::var_os("RSYM_TEST_ISOLATED_TARGET_DIR").is_none()
    {
        let exe = std::env::current_exe().expect("current test exe");
        // (a) Clean env: verifies `.cargo/config.toml` `[build] target-dir`.
        let out_clean = std::process::Command::new(&exe)
            .args([
                "--exact",
                "custom_target_dir_config_toml_out_dir_and_proc_macro_e2e",
                "--nocapture",
            ])
            .env_remove("CARGO_TARGET_DIR")
            .env("RSYM_TEST_ISOLATED_TARGET_DIR", "config_toml")
            .output()
            .expect("spawn clean-env custom_target_dir test");
        assert!(
            out_clean.status.success(),
            "clean-env `.cargo/config.toml` target-dir child failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out_clean.stdout),
            String::from_utf8_lossy(&out_clean.stderr),
        );

        // (b) Explicit isolated `CARGO_TARGET_DIR`: verifies env-var override precedence matches
        //     between `cargo build` and `rsym-index` without touching `.cargo/config.toml`.
        let env_tmp = TempWs::new("custom-target-dir-env-override");
        let env_target = env_tmp.0.join("env-override-target");
        let out_env = std::process::Command::new(&exe)
            .args([
                "--exact",
                "custom_target_dir_config_toml_out_dir_and_proc_macro_e2e",
                "--nocapture",
            ])
            .env("CARGO_TARGET_DIR", &env_target)
            .env("RSYM_TEST_ISOLATED_TARGET_DIR", "env_override")
            .output()
            .expect("spawn env-override custom_target_dir test");
        assert!(
            out_env.status.success(),
            "env-override `CARGO_TARGET_DIR` child failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out_env.stdout),
            String::from_utf8_lossy(&out_env.stderr),
        );
        return;
    }

    let (tmp, ws, custom_target, app_lib_path, app_lib) = setup_fixture("custom-target-dir-e2e");
    let expected_target = match std::env::var_os("CARGO_TARGET_DIR") {
        Some(v) => std::path::PathBuf::from(v),
        None => custom_target.clone(),
    };

    // Run `cargo build` with the EXACT SAME environment that `rsym-index` inherits so Cargo's
    // target-dir precedence (`CARGO_TARGET_DIR` > `.cargo/config.toml`) is consistent.
    let status = std::process::Command::new(&cargo)
        .arg("build")
        .current_dir(&ws)
        .status()
        .expect("spawn cargo build");
    assert!(
        status.success(),
        "fixture build with custom target-dir must succeed"
    );
    assert!(
        !ws.join("target").exists(),
        "default ws/target must not be used when custom target-dir is active"
    );

    let gen_rs = find_gen_rs(&expected_target).unwrap_or_else(|| {
        panic!(
            "expected build.rs OUT_DIR/gen.rs under expected target-dir {}",
            expected_target.display()
        )
    });
    let canon_expected_target = fs::canonicalize(&expected_target).unwrap();
    let canon_gen_rs = fs::canonicalize(&gen_rs).unwrap();

    // Assert `discover_workspace_with_config` observes the exact same `target_directory` as `cargo build`.
    let discovered = rsym_index::discovery::discover_workspace_with_config(
        &ws.join("Cargo.toml"),
        false,
        true,
        &rsym_index::CargoConfig::default(),
    )
    .expect("discover workspace");
    let canon_discovered_target = fs::canonicalize(&discovered.target_directory).unwrap();
    assert_eq!(
        canon_discovered_target, canon_expected_target,
        "rsym-index target_directory must match cargo build target-dir"
    );

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: true,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();
    let defs = engine
        .goto_def_at_offset(
            &app_lib_path,
            byte_of_sub(app_lib, "g: CustomTargetGen", "CustomTargetGen"),
            None,
        )
        .unwrap();
    assert!(
        !defs.is_empty() && defs[0].name == "CustomTargetGen",
        "OUT_DIR item under custom target-dir must resolve: {defs:?}"
    );
    assert_eq!(
        fs::canonicalize(&defs[0].location.file).unwrap(),
        canon_gen_rs,
        "CustomTargetGen must resolve to exact OUT_DIR/gen.rs under active target-dir"
    );
}

#[test]
fn phase1_type_pareto_fixes_and_hover_range_unit() {
    let tmp = TempWs::new("p1-type-pareto");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"p1_pareto\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();

    let inner_src = r#"pub struct Item {
    pub flag: bool,
    pub label: u64,
}

pub struct Bag {
    pub items: Vec<Item>,
}

pub struct ErrKind;
pub type AliasResult<T> = Result<T, ErrKind>;
"#;

    let spawn_mod_src = r#"pub struct JoinHandle<T>(pub T);

pub fn spawn<F: core::future::Future>(f: F) -> JoinHandle<F::Output> {
    let _ = f;
    loop {}
}
"#;

    let lib_src = r#"pub mod inner;
pub mod spawn;

use inner::{AliasResult as LocalRes, Bag, ErrKind};
pub use spawn::spawn;

/// # Doc-commented impl header (regression for OUTER_DOC_COMMENT in `extract_item_header_text`)
#[allow(dead_code)]
pub struct Builder {
    pub name: String,
    pub count: usize,
    pub cb: fn(usize) -> bool,
}

/// # Basic API
impl Builder {
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        let converted = name.into();
        self.name = converted;
        self
    }

    pub fn invoke_cb(&self) -> bool {
        let res = (self.cb)(self.count);
        res
    }
}

pub struct Shadow;
pub enum Strategy {
    Shadow(u32),
    Other(bool),
}

impl Strategy {
    pub fn check(&self) -> bool {
        use self::Strategy::*;
        match *self {
            Shadow(ref n) => {
                let captured = n;
                *captured > 0
            }
            Other(b) => b,
        }
    }
}

pub fn exercise(bag: &Bag, input: Option<&str>, cow: std::borrow::Cow<'_, str>) -> LocalRes<usize> {
    // 1. Cross-module field origin stamping (Item is NOT imported in lib.rs!)
    for it in &bag.items {
        let f = it.flag;
        let _ = f;
    }

    // 2. Built-in macros + empty vec![] back-propagation + slice::get (no `&Output`)
    let tags = vec!["alpha", "beta"];
    let first_tag = tags.get(0);
    let mut dyn_vec = vec![];
    dyn_vec.push(42u32);
    let dyn_item = dyn_vec.get(0);
    let is_unix = cfg!(unix);
    let has_input = matches!(input, Some(_));

    // 3. Primitive assoc callback (`str::trim`) + `Cow::into_owned()` + `Cow` pattern bindings
    let trimmed = input.map(str::trim);
    let owned_cow = cow.into_owned();
    let from_cow = match std::borrow::Cow::Borrowed("hi") {
        std::borrow::Cow::Borrowed(s) => s.len(),
        std::borrow::Cow::Owned(s) => s.len(),
    };

    // 4. Dual-namespace `mod spawn` + `fn spawn` + callee generic `F::Output` normalization
    let handle = spawn(async { 99usize });

    // 5. Expected return propagation for `return Err(...)` + diverging `!` in `match`
    let num = match input {
        Some(s) => s.len(),
        None => return Err(ErrKind),
    };

    // 6. Struct literal FRU `..Default::default()` + `Self`-substituted `Vec::new()` expected type
    let mut cfg = Builder {
        count: num,
        ..Default::default()
    };
    cfg.count += from_cow;

    let _ = (
        first_tag,
        dyn_item,
        is_unix,
        has_input,
        trimmed,
        owned_cow,
        handle,
        cfg,
    );
    Ok(num)
}

#[cfg(test)]
mod tests {
    use super::*;
    pub fn helper_in_inline_mod(b: Builder) -> Builder {
        b.with_name("hello")
    }
}
"#;

    let inner_path = ws.join("src/inner.rs");
    let spawn_path = ws.join("src/spawn.rs");
    let lib_path = ws.join("src/lib.rs");
    fs::write(&inner_path, inner_src).unwrap();
    fs::write(&spawn_path, spawn_mod_src).unwrap();
    fs::write(&lib_path, lib_src).unwrap();

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    let hover_sig = |needle: &str, sub: &str| -> String {
        engine
            .hover_at_offset(&lib_path, byte_of_sub(lib_src, needle, sub), None)
            .unwrap()
            .unwrap_or_else(|| panic!("expected hover at `{needle}` -> `{sub}`"))
            .def
            .signature
    };

    // Doc-commented `impl Builder` binds `self: Builder`, `impl Into<String>` `.into()` yields `String`,
    // and indirect `(self.cb)(...)` yields `bool`!
    assert_eq!(hover_sig("self.name = converted;", "self"), "self: Builder");
    assert_eq!(
        hover_sig("let converted = name.into();", "converted"),
        "let converted: String"
    );
    assert_eq!(
        hover_sig("let res = (self.cb)(self.count);", "res"),
        "let res: bool"
    );

    // Scrutinee enum variant `Strategy::Shadow` beats unrelated `struct Shadow` in `use Strategy::*;`!
    assert_eq!(
        hover_sig("let captured = n;", "captured"),
        "let captured: &u32"
    );

    // Cross-module field origin stamping resolves `it.flag` without importing `inner::Item`!
    assert_eq!(hover_sig("let f = it.flag;", "f"), "let f: bool");

    // `vec!["alpha", "beta"]`, `vec![]` + `.push(42u32)` backprop, `slice::get` (no `&Output`),
    // `cfg!`, `matches!`, `str::trim`, `Cow::into_owned()`, and dual-namespace `spawn(async { 99usize })`!
    assert_eq!(hover_sig("let tags = vec!", "tags"), "let tags: Vec<&str>");
    assert_eq!(
        hover_sig("let first_tag = tags.get(0);", "first_tag"),
        "let first_tag: Option<&str>"
    );
    assert_eq!(
        hover_sig("let mut dyn_vec = vec![];", "dyn_vec"),
        "let dyn_vec: Vec<u32>"
    );
    assert_eq!(
        hover_sig("let dyn_item = dyn_vec.get(0);", "dyn_item"),
        "let dyn_item: Option<&u32>"
    );
    assert_eq!(
        hover_sig("let is_unix = cfg!(unix);", "is_unix"),
        "let is_unix: bool"
    );
    assert_eq!(
        hover_sig("let has_input = matches!(", "has_input"),
        "let has_input: bool"
    );
    assert_eq!(
        hover_sig("let trimmed = input.map(str::trim);", "trimmed"),
        "let trimmed: Option<&str>"
    );
    assert_eq!(
        hover_sig("let owned_cow = cow.into_owned();", "owned_cow"),
        "let owned_cow: String"
    );
    assert_eq!(
        hover_sig("let handle = spawn(async { 99usize });", "handle"),
        "let handle: JoinHandle<usize>"
    );
    assert_eq!(
        hover_sig("let num = match input {", "num"),
        "let num: usize"
    );

    // `hover_range` selects exact local binding type over enclosing unit block!
    let x_start = byte_of_sub(lib_src, "let num = match input {", "num");
    let mut loc_cache = rsym_resolve::EphemeralLineCache::default();
    let range_res = engine
        .hover_range_with_overlay_cache(&lib_path, x_start, x_start + 3, None, None, &mut loc_cache)
        .unwrap()
        .expect("hover_range on local binding `num`");
    assert_eq!(range_res.def.signature, "usize");
}

#[test]
fn phase2_type_pareto_and_conformance_regressions() {
    let tmp = TempWs::new("p2-type-pareto");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src/ctx")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"p2_pareto\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();

    // 1. Transparent `str` re-export alias (like `syn::export::str`) must NOT disable primitive fast path,
    //    plus same-crate `macro_rules! T` (constant enum variant) and `assert_eq_printed!` (unit).
    let kinds_src = r#"pub type str = core::primitive::str;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SyntaxKind {
    IDENT,
    SEMICOLON,
    MUT_KW,
}

#[macro_export]
macro_rules! T {
    [;] => { $crate::kinds::SyntaxKind::SEMICOLON };
    [mut] => { $crate::kinds::SyntaxKind::MUT_KW };
}

#[macro_export]
macro_rules! assert_eq_printed {
    ($a:expr, $b:expr) => {
        assert_eq!($a, $b);
    };
}
"#;

    // 2. Parent-module `thread_local!` (`use super::CONTEXT; CONTEXT.try_with(|ctx| ...)`).
    let ctx_mod_src = r#"pub mod sub;

pub struct RuntimeCtx {
    pub depth: u32,
}

impl RuntimeCtx {
    pub fn current_depth(&self) -> u32 {
        self.depth
    }
}

thread_local! {
    static CONTEXT: RuntimeCtx = RuntimeCtx { depth: 1 };
}
"#;

    let ctx_sub_src = r#"use super::CONTEXT;

pub fn read_tls_depth() -> Option<u32> {
    CONTEXT.try_with(|ctx| ctx.current_depth()).ok()
}
"#;

    // 3. Main library exercising all Phase 2 Pareto & RA conformance fixes.
    let lib_src = r#"pub mod ctx;
pub mod kinds;

use std::cell::RefCell;
use std::future::Future;
use std::io;
use std::pin::Pin;
use std::task::{Context, Poll};

// `#[cfg(not(test))]` alias fallback when `#[cfg(test)]` sibling points to an unexpanded mock
// (`tokio/src/fs/file.rs` `#[cfg(test)] use super::mocks::MockFile as StdFile;`).
#[cfg(test)]
use nonexistent_mock::MockFile as StdFile;
#[cfg(not(test))]
use std::fs::File as StdFile;

pub struct FileHandle {
    pub std: std::sync::Arc<StdFile>,
}

impl FileHandle {
    pub fn check_sync(&self) -> io::Result<()> {
        let f = self.std.clone();
        f.sync_all()
    }
}

// Same-name `Deref::Target` wrapper (`tokio::loom::std::AtomicUsize -> core::sync::atomic::AtomicUsize`).
pub struct AtomicUsize(core::sync::atomic::AtomicUsize);
impl core::ops::Deref for AtomicUsize {
    type Target = core::sync::atomic::AtomicUsize;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

// Trait default method (`Self: MyTrait`) + associated-type trait bounds (`S::SerializeMap`, `Self::Captures`).
pub trait MapWriter {
    fn end(self) -> Result<(), u32>;
}
pub trait CustomSerializer {
    type SerializeMap: MapWriter;
    fn serialize_map(self) -> Result<Self::SerializeMap, u32>;
    fn write_empty(self) -> Result<(), u32>
    where
        Self: Sized,
    {
        let map = self.serialize_map()?;
        map.end()
    }
}

// Generic parameter `W` must NOT be hijacked by unrelated struct `W`!
pub struct W {
    pub wrong: bool,
}
pub trait WriterLike {
    fn flush_now(&mut self) -> usize;
}
pub fn generic_no_hijack<W: WriterLike>(w: &mut W) -> usize {
    let flushed = w.flush_now();
    flushed
}

// `pin_project_lite::pin_project!` struct & enum `.project()` synthesis.
macro_rules! pin_project {
    ($($tt:tt)*) => {};
}

pin_project! {
    pub struct FlushFut<'a, A> {
        a: &'a mut A,
        #[pin]
        done: bool,
    }
}

impl<A: WriterLike> Future for FlushFut<'_, A> {
    type Output = io::Result<usize>;
    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        let me = self.project();
        let n = me.a.flush_now();
        Poll::Ready(Ok(n))
    }
}

pin_project! {
    #[project = MaybeDoneProj]
    pub enum MaybeDone<Fut: Future> {
        Future { #[pin] future: Fut },
        Done { output: Fut::Output },
        Gone,
    }
}

impl<Fut: Future> MaybeDone<Fut> {
    pub fn poll_step(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Fut::Output> {
        match self.project() {
            MaybeDoneProj::Future { future } => future.poll(cx),
            MaybeDoneProj::Done { output } => {
                let _out_ref = output;
                Poll::Pending
            }
            MaybeDoneProj::Gone => Poll::Pending,
        }
    }
}

pub struct Interpolator {
    pub buf: RefCell<Vec<u8>>,
}

pub struct Sender<T>(std::marker::PhantomData<T>);
pub struct Receiver<T>(std::marker::PhantomData<T>);
impl<T> Sender<T> {
    pub fn send(&self, _v: T) {}
}
pub fn make_channel<T>() -> (Sender<T>, Receiver<T>) {
    (
        Sender(std::marker::PhantomData),
        Receiver(std::marker::PhantomData),
    )
}

pub fn exercise_phase2(
    atom: &AtomicUsize,
    raw_p: *mut u8,
    arr: [u32; 4],
    s: &str,
) -> io::Result<usize> {
    // Same-name Deref::Target wrapper
    let loaded = atom.load(core::sync::atomic::Ordering::Relaxed);
    // Raw pointer inherent method
    let cast_p = raw_p.cast::<u16>();
    // Fixed-size array unsizing `[T; N] -> [T]` + `array_repeat_exp`
    let slice_len = arr.len();
    let rep_arr = [0u32; 8];
    // Primitive `ToString` & `str` shadow immunity
    let as_str = loaded.to_string();
    let trimmed_len = s.trim().len();
    // Same-crate `macro_rules!` (`T!` -> `SyntaxKind`, `assert_eq_printed!` -> `()`)
    let tok_kind = T![;];
    let unit_assert = assert_eq_printed!(slice_len, 4usize);
    // Expected-type propagation into `RefCell::new(vec![])` + `vec![(), (), ()]`
    let interp = Interpolator {
        buf: RefCell::new(vec![]),
    };
    let units = vec![(), (), ()];
    // Back-propagated `vec![]` local + tuple sibling back-prop (`make_channel`)
    let mut collected = vec![];
    collected.push(10u64);
    let (tx, rx) = make_channel();
    tx.send(true);
    // Closure parameter back-prop (`|z| x + z`) + `FnMut` capture + `FnOnce` move
    let base = 2i32;
    let add_closure = |z| base + z;
    let mut counter = 0i32;
    let mut inc_closure = || {
        counter += 1;
        counter
    };
    let owned = String::new();
    let move_closure = || owned;
    let _ = (
        cast_p,
        rep_arr,
        as_str,
        trimmed_len,
        tok_kind,
        unit_assert,
        interp,
        units,
        collected,
        rx,
        add_closure,
        inc_closure,
        move_closure,
    );
    Ok(slice_len)
}

// Mutual `impl FnOnce` closure cycle must never panic or stack overflow!
pub fn mutual_closure_cycle() {
    fn f() -> impl FnOnce() {
        move || {
            g()();
        }
    }
    fn g() -> impl FnOnce() {
        move || {
            f()();
        }
    }
    let _ = f();
}
"#;

    let kinds_path = ws.join("src/kinds.rs");
    let ctx_mod_path = ws.join("src/ctx.rs");
    let ctx_sub_path = ws.join("src/ctx/sub.rs");
    let lib_path = ws.join("src/lib.rs");
    fs::write(&kinds_path, kinds_src).unwrap();
    fs::write(&ctx_mod_path, ctx_mod_src).unwrap();
    fs::write(&ctx_sub_path, ctx_sub_src).unwrap();
    fs::write(&lib_path, lib_src).unwrap();

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    let hover_sig = |path: &PathBuf, src: &str, needle: &str, sub: &str| -> String {
        engine
            .hover_at_offset(path, byte_of_sub(src, needle, sub), None)
            .unwrap()
            .unwrap_or_else(|| panic!("expected hover at `{needle}` -> `{sub}`"))
            .def
            .signature
    };

    // 1. `#[cfg(not(test))] use std::fs::File as StdFile;` resolves `f.sync_all()`!
    let sync_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "f.sync_all()", "sync_all"),
            None,
        )
        .unwrap();
    assert_eq!(sync_defs[0].name, "sync_all");

    // 2. Parent-module `thread_local!` (`CONTEXT.try_with(|ctx| ctx.current_depth())`)!
    let tls_defs = engine
        .goto_def_at_offset(
            &ctx_sub_path,
            byte_of_sub(ctx_sub_src, "ctx.current_depth()", "current_depth"),
            None,
        )
        .unwrap();
    assert_eq!(tls_defs[0].name, "current_depth");

    // 3. Same-name Deref::Target wrapper (`AtomicUsize -> core::sync::atomic::AtomicUsize`),
    //    raw pointer `.cast()`, array unsizing `.len()`, `[0u32; 8]` repeat hover,
    //    primitive `.to_string()`, `str` shadow immunity, same-crate `T!` & `assert_eq_printed!`!
    assert_eq!(
        hover_sig(&lib_path, lib_src, "let loaded = atom.load", "loaded"),
        "let loaded: usize"
    );
    let cast_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "raw_p.cast::<u16>()", "cast"),
            None,
        )
        .unwrap();
    assert_eq!(cast_defs[0].name, "cast");
    let cast_sig = hover_sig(&lib_path, lib_src, "let cast_p = raw_p.cast", "cast_p");
    assert!(
        cast_sig.contains("u16"),
        "expected cast_p to instantiate u16, got: {cast_sig}"
    );
    assert_eq!(
        hover_sig(
            &lib_path,
            lib_src,
            "let slice_len = arr.len();",
            "slice_len"
        ),
        "let slice_len: usize"
    );
    assert_eq!(
        hover_sig(&lib_path, lib_src, "let rep_arr = [0u32; 8];", "rep_arr"),
        "let rep_arr: [u32; 8]"
    );
    assert_eq!(
        hover_sig(
            &lib_path,
            lib_src,
            "let as_str = loaded.to_string();",
            "as_str"
        ),
        "let as_str: String"
    );
    assert_eq!(
        hover_sig(
            &lib_path,
            lib_src,
            "let trimmed_len = s.trim().len();",
            "trimmed_len"
        ),
        "let trimmed_len: usize"
    );
    assert_eq!(
        hover_sig(&lib_path, lib_src, "let tok_kind = T![;];", "tok_kind"),
        "let tok_kind: SyntaxKind"
    );
    assert_eq!(
        hover_sig(
            &lib_path,
            lib_src,
            "let unit_assert = assert_eq_printed!",
            "unit_assert"
        ),
        "let unit_assert: ()"
    );

    // 4. `vec![(), (), ()]`, back-prop `vec![]`, tuple sibling `make_channel()` back-prop,
    //    and closure param back-prop (`Fn`, `FnMut`, `FnOnce`)!
    assert_eq!(
        hover_sig(&lib_path, lib_src, "let units = vec![(), (), ()];", "units"),
        "let units: Vec<()>"
    );
    assert_eq!(
        hover_sig(
            &lib_path,
            lib_src,
            "let mut collected = vec![];",
            "collected"
        ),
        "let collected: Vec<u64>"
    );
    assert_eq!(
        hover_sig(&lib_path, lib_src, "        rx,", "rx"),
        "let rx: Receiver<bool>"
    );
    assert_eq!(
        hover_sig(
            &lib_path,
            lib_src,
            "let add_closure = |z| base + z;",
            "add_closure"
        ),
        "let add_closure: impl Fn(i32) -> i32"
    );
    assert_eq!(
        hover_sig(
            &lib_path,
            lib_src,
            "let mut inc_closure = || {",
            "inc_closure"
        ),
        "let inc_closure: impl FnMut() -> i32"
    );
    assert_eq!(
        hover_sig(
            &lib_path,
            lib_src,
            "let move_closure = || owned;",
            "move_closure"
        ),
        "let move_closure: impl FnOnce() -> String"
    );

    // 5. Associated-type trait bound (`map.end()` in trait default method `write_empty`)
    //    & generic param `W` non-hijacking (`w.flush_now()`)!
    let end_defs = engine
        .goto_def_at_offset(&lib_path, byte_of_sub(lib_src, "map.end()", "end"), None)
        .unwrap();
    assert_eq!(end_defs[0].name, "end");

    assert_eq!(
        hover_sig(
            &lib_path,
            lib_src,
            "let flushed = w.flush_now();",
            "flushed"
        ),
        "let flushed: usize"
    );

    // 6. `pin_project!` struct `.project()` (`me.a.flush_now()`) & enum `MaybeDoneProj` (`future.poll(cx)`)!
    assert_eq!(
        hover_sig(&lib_path, lib_src, "let n = me.a.flush_now();", "n"),
        "let n: usize"
    );
    let poll_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "future.poll(cx)", "poll"),
            None,
        )
        .unwrap();
    assert_eq!(poll_defs[0].name, "poll");

    // 7. Mutual `impl FnOnce` closure cycle completes without panic!
    let hints = engine
        .inlay_hints_for_range(&lib_path, 0, lib_src.len() as u32, None)
        .unwrap();
    assert!(!hints.is_empty());
}

#[test]
fn local_struct_same_name_field_and_method_never_hijacks_goto_def() {
    let tmp = TempWs::new("p2-local-field-vs-method");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"local_field_vs_method\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();

    let lib_src = r#"pub trait HasCx {
    fn cx(&self) -> u32;
}

pub fn outer(val: u32) -> u32 {
    struct LocalCtx {
        cx: u32,
    }
    impl HasCx for LocalCtx {
        fn cx(&self) -> u32 {
            self.cx
        }
    }
    let ctx = LocalCtx { cx: val };
    ctx.cx()
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // `self.cx` inside `impl HasCx for LocalCtx { fn cx(&self) -> u32 { self.cx } }` MUST NOT
    // hijack Go-to-Def to the getter method `fn cx(&self)`!
    let defs = engine
        .goto_def_at_offset(&lib_path, byte_of_sub(lib_src, "self.cx", "cx"), None)
        .unwrap();
    assert!(
        !defs.iter().any(|d| d.kind == "fn"),
        "field access `self.cx` must never jump to getter method `fn cx`, got: {defs:?}"
    );
}

#[test]
fn phase3_inlay_hints_and_hover_conformance_regressions() {
    let tmp = TempWs::new("p3-inlay-hover-reg");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"p3_inlay_hover\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();

    let lib_src = r#"pub trait Sized {}
pub trait MyDefault {
    fn make_default() -> Self;
}
pub trait T2 {}
pub trait HasAssoc {
    type Assoc;
    fn get_assoc(&self) -> Self::Assoc;
}
pub trait BoundA {}
pub trait BoundB {}

pub struct Life<'a>(pub &'a str);

pub fn ptr_rpit() -> *const (impl Fn(f64, f64) -> u32 + BoundA) {
    loop {}
}

pub fn make_extern() -> extern "C" fn() {
    loop {}
}

pub fn bar<const N: usize>(_x: impl BoundA) {}

pub fn test_inlays<'a, G: HasAssoc<Assoc: T2 + 'static>, U: HasAssoc<Assoc = ()>>(
    s: &'a str,
    g: G,
    u: U,
) {
    let l_static = Life::<'static>("hi");
    let l_local = Life::<'a>(s);
    let p = ptr_rpit();
    let ga = g.get_assoc();
    let ua = u.get_assoc();
    let _ = (l_static, l_local, p, ga, ua);
}

pub fn test_hovers(val: i32, deep: &&&&&i32, ext: extern "C" fn()) {
    let _s = "hello";
    let _b = b'a';
    let _c = 'z';
    let _f = 3.25f64;
    let _n = 42i32;
    let _fmt = format_args!("{val}");
    let _d = *deep;
    let cb = bar::<3>;
    cb(true);
    let uninit;
    let _ = (ext, cb, uninit);
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // 1. Inlay hints: lifetime args (`S<'static>`, `S<'_>`), raw-ptr RPIT parens,
    //    assoc-bound collapse (`impl T2 + 'static`), and explicit unit projection (`: ()`).
    let hints = engine
        .inlay_hints_for_range(&lib_path, 0, lib_src.len() as u32, None)
        .unwrap();
    let hint_labels: Vec<&str> = hints.iter().map(|h| h.label.as_str()).collect();
    assert!(
        hint_labels.contains(&": Life<'static>"),
        "expected `: Life<'static>` hint, got: {hint_labels:?}"
    );
    assert!(
        hint_labels.contains(&": Life<'_>"),
        "expected `: Life<'_>` hint, got: {hint_labels:?}"
    );
    assert!(
        hint_labels.contains(&": *const (impl Fn(f64, f64) -> u32 + BoundA)"),
        "expected parenthesized `*const (impl Fn... + BoundA)` hint, got: {hint_labels:?}"
    );
    assert!(
        hint_labels.contains(&": impl T2 + 'static"),
        "expected assoc-bound `: impl T2 + 'static` hint, got: {hint_labels:?}"
    );
    assert!(
        hint_labels.contains(&": ()"),
        "expected explicit assoc equality `: ()` hint, got: {hint_labels:?}"
    );

    let hover_sig = |needle: &str, sub: &str| -> String {
        engine
            .hover_at_offset(&lib_path, byte_of_sub(lib_src, needle, sub), None)
            .unwrap()
            .unwrap_or_else(|| panic!("no hover at `{sub}` in `{needle}`"))
            .def
            .signature
    };

    // 2. Hover: literal hovers, implicit `format_args!("{val}")` capture, multi-ref peel,
    //    `extern "C" fn()`, fn-item APIT backprop, and uninitialized `{unknown}` binding.
    assert_eq!(hover_sig("let _s = \"hello\";", "hello"), "&'static str");
    assert_eq!(hover_sig("let _b = b'a';", "b'a'"), "u8");
    assert_eq!(hover_sig("let _c = 'z';", "'z'"), "char");
    assert_eq!(hover_sig("let _f = 3.25f64;", "3.25f64"), "f64");
    assert_eq!(hover_sig("let _n = 42i32;", "42i32"), "i32");
    assert!(
        hint_labels.contains(&": &&&&i32"),
        "expected multi-ref peel `: &&&&i32` hint, got: {hint_labels:?}"
    );
    assert_eq!(hover_sig("format_args!(\"{val}\")", "val"), "val: i32");
    assert_eq!(
        hover_sig("ext: extern \"C\" fn()", "ext"),
        "ext: extern \"C\" fn()"
    );
    assert_eq!(hover_sig("cb(true);", "cb"), "let cb: fn bar<3>(bool)");
    assert_eq!(hover_sig("let uninit;", "uninit"), "let uninit: {unknown}");
}

#[test]
fn phase3_tier2_type_and_call_coverage_regressions() {
    let tmp = TempWs::new("p3-tier2-coverage-reg");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"p3_tier2_cov\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();

    let lib_src = r#"pub mod fmt_mod {
    pub trait MyDisplay {
        fn fmt_out(&self) -> u32;
    }
    pub trait MyToString {
        fn make_str(&self) -> u32;
    }
    impl<T: MyDisplay> MyToString for T {
        fn make_str(&self) -> u32 {
            self.fmt_out()
        }
    }
    pub trait FmtTrait {
        fn render_len(&self) -> usize;
    }
    pub struct RichFmt;
    impl FmtTrait for RichFmt {
        fn render_len(&self) -> usize { 1 }
    }
    pub use RichFmt as DefaultFmt;
}

pub mod owner_mod {
    pub trait PrivateTrait {
        fn hidden_tag(&self) -> i64;
    }
}

pub struct ErrBox<F = fmt_mod::DefaultFmt> {
    pub formatter: F,
}

impl<F: fmt_mod::FmtTrait> ErrBox<F> {
    pub fn err_code(&self) -> u16 { 7 }
}

pub struct FirstType;
pub struct SecondType;
impl fmt_mod::MyDisplay for FirstType {
    fn fmt_out(&self) -> u32 { 1 }
}
impl fmt_mod::MyDisplay for SecondType {
    fn fmt_out(&self) -> u32 { 2 }
}

// Enclosing `impl Trait for Type` makes `PrivateTrait` auto-in-scope inside the impl without `use`.
impl owner_mod::PrivateTrait for FirstType {
    fn hidden_tag(&self) -> i64 {
        let other = FirstType;
        other.hidden_tag()
    }
}

pub struct MyArc<T>(pub T);
impl<T> MyArc<T> {
    pub fn clone_arc(&self) -> MyArc<T> { loop {} }
}

pub enum MyPoll<T> {
    Ready(T),
    Pending,
}
pub enum MyRes<T, E> {
    Ok(T),
    Err(E),
}
pub struct MyErr;
pub type ShortRes<T> = MyRes<T, MyErr>;

pub trait MyFuture {
    type Output;
    fn poll_me(&mut self) -> MyPoll<Self::Output>;
}

pub struct MyPin<P>(pub P);

pub fn nested_local_struct_and_ufcs(arc: &MyArc<u64>, e: ErrBox, raw: *const u32) -> (u32, u16, *mut u32) {
    use fmt_mod::MyToString;
    let s1 = FirstType.make_str();
    let s2 = SecondType.make_str();
    let code = e.err_code();
    let cloned = MyArc::clone_arc(arc);
    let inner_val = cloned.0;
    let cast_ptr = raw as *mut _;

    struct LocalWr {
        cnt: usize,
    }
    impl MyFuture for LocalWr {
        type Output = ShortRes<u32>;
        fn poll_me(&mut self) -> MyPoll<Self::Output> {
            let n = self.cnt;
            let _ = n;
            MyPoll::Ready(MyRes::Ok(1u32))
        }
    }

    let mut opt_slot = None;
    opt_slot = Some(42usize);
    let Some(opt_unwrapped) = opt_slot else {
        loop {}
    };

    let _ = (s1, inner_val, opt_unwrapped);
    (s2, code, cast_ptr)
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    let hover_sig = |needle: &str, sub: &str| -> String {
        engine
            .hover_at_offset(&lib_path, byte_of_sub(lib_src, needle, sub), None)
            .unwrap()
            .unwrap_or_else(|| panic!("no hover at `{sub}` in `{needle}`"))
            .def
            .signature
    };

    // 1. Blanket-impl dep-trait propagation on 2nd type (`MyToString -> MyDisplay` on `SecondType`).
    assert_eq!(
        hover_sig("let s2 = SecondType.make_str();", "s2"),
        "let s2: u32"
    );
    let s2_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "SecondType.make_str()", "make_str"),
            None,
        )
        .unwrap();
    assert_eq!(s2_defs[0].name, "make_str");

    // 2. Re-export alias default generic arg (`ErrBox<DefaultFmt>` -> `impl ErrBox<RichFmt>::err_code`).
    assert_eq!(
        hover_sig("let code = e.err_code();", "code"),
        "let code: u16"
    );

    // 3. Enclosing `impl Trait for Type` auto-in-scope without `use`.
    let hidden_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "other.hidden_tag()", "hidden_tag"),
            None,
        )
        .unwrap();
    assert_eq!(hidden_defs[0].name, "hidden_tag");

    // 4. UFCS shorthand `&self` unification (`MyArc::clone_arc(arc)` -> `MyArc<u64>`, `.0` -> `u64`).
    assert_eq!(
        hover_sig("let cloned = MyArc::clone_arc(arc);", "cloned"),
        "let cloned: MyArc<u64>"
    );
    assert_eq!(
        hover_sig("let inner_val = cloned.0;", "inner_val"),
        "let inner_val: u64"
    );

    // 5. Wildcard raw-pointer cast (`raw as *mut _`) resolves concrete `*mut u32`!
    let hints = engine
        .inlay_hints_for_range(&lib_path, 0, lib_src.len() as u32, None)
        .unwrap();
    let hint_labels: Vec<&str> = hints.iter().map(|h| h.label.as_str()).collect();
    assert!(
        hint_labels.contains(&": *mut u32"),
        "expected `: *mut u32` inlay hint for `raw as *mut _`, got: {hint_labels:?}"
    );

    // 6. Ancestor function-local struct field inside nested `impl` (`LocalWr::cnt` -> `usize`),
    //    plus `let mut opt_slot = None; opt_slot = Some(42usize); let Some(opt_unwrapped) = ...` backprop.
    assert_eq!(hover_sig("let n = self.cnt;", "n"), "let n: usize");
    assert_eq!(
        hover_sig("let Some(opt_unwrapped) = opt_slot else {", "opt_unwrapped"),
        "let opt_unwrapped: usize"
    );
}

#[test]
fn concrete_trait_default_wins_over_autoref_blanket_and_closure_assoc_normalizes_and_impl_self_refs_isolated()
 {
    let tmp = TempWs::new("rg-and-static-ref-fixes");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"rg_fixes\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();

    let lib_src = r#"pub trait MyCaptures {
    fn get(&self, idx: usize) -> Option<usize>;
}

pub trait MyMatcher {
    type Captures: MyCaptures;

    fn try_find_iter(&self) -> bool {
        true
    }

    fn captures_iter<F>(&self, mut matched: F) -> bool
    where
        F: FnMut(&Self::Captures) -> bool,
    {
        let _ = &mut matched;
        true
    }
}

impl<'a, M: MyMatcher + ?Sized> MyMatcher for &'a M {
    type Captures = M::Captures;

    fn try_find_iter(&self) -> bool {
        (**self).try_find_iter()
    }

    fn captures_iter<F>(&self, matched: F) -> bool
    where
        F: FnMut(&Self::Captures) -> bool,
    {
        (**self).captures_iter(matched)
    }
}

pub struct RegexCaps;
impl MyCaptures for RegexCaps {
    fn get(&self, idx: usize) -> Option<usize> {
        Some(idx)
    }
}

pub struct RegexMatcher;
impl MyMatcher for RegexMatcher {
    type Captures = RegexCaps;
}

pub fn check_matcher_calls() {
    let owned = RegexMatcher;
    let _a = owned.try_find_iter();
    let borrowed = &owned;
    let _b = borrowed.try_find_iter();
    let _c = owned.captures_iter(|caps| {
        let g = caps.get(0);
        g.is_some()
    });
}

// Generic trait impl isolation for `Self::print(...)` in find_refs!
pub trait IrPrint<T> {
    fn print(t: &T) -> usize;
    fn print_debug(t: &T) -> usize;
}

pub struct AliasA;
pub struct AliasB;
pub struct Interner;

impl IrPrint<AliasA> for Interner {
    fn print(_t: &AliasA) -> usize {
        1
    }
    fn print_debug(t: &AliasA) -> usize {
        Self::print(t)
    }
}

impl IrPrint<AliasB> for Interner {
    fn print(_t: &AliasB) -> usize {
        2
    }
    fn print_debug(t: &AliasB) -> usize {
        Self::print(t)
    }
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // 1. Owned `RegexMatcher` inherits default `MyMatcher::try_find_iter`, NOT blanket `impl MyMatcher for &M`!
    let line_of = |off: u32| -> u32 {
        lib_src[..off as usize]
            .bytes()
            .filter(|&b| b == b'\n')
            .count() as u32
            + 1
    };
    let trait_default_line = line_of(byte_of_sub(
        lib_src,
        "fn try_find_iter(&self) -> bool {\n        true",
        "try_find_iter",
    ));
    let blanket_override_line =
        line_of(byte_of_sub(lib_src, "(**self).try_find_iter()", "(**self)")) - 1;
    let owned_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let _a = owned.try_find_iter();", "try_find_iter"),
            None,
        )
        .unwrap();
    assert_eq!(owned_defs.len(), 1);
    assert_eq!(
        owned_defs[0].location.line, trait_default_line,
        "owned RegexMatcher.try_find_iter() must jump to trait default (line {trait_default_line}), not blanket impl (line {blanket_override_line}): {owned_defs:?}"
    );

    // 2. Borrowed `&RegexMatcher` still resolves to blanket `impl<'a, M: MyMatcher> MyMatcher for &'a M::try_find_iter`!
    let borrowed_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(
                lib_src,
                "let _b = borrowed.try_find_iter();",
                "try_find_iter",
            ),
            None,
        )
        .unwrap();
    assert_eq!(borrowed_defs.len(), 1);
    assert_eq!(
        borrowed_defs[0].location.line, blanket_override_line,
        "borrowed (&RegexMatcher).try_find_iter() must resolve to blanket impl override: {borrowed_defs:?}"
    );

    // 3. Closure param `|caps|` normalizes `&Self::Captures` -> `&RegexCaps`, so `caps.get(0)` jumps to `impl MyCaptures for RegexCaps::get`!
    let impl_get_line = line_of(byte_of_sub(lib_src, "Some(idx)", "Some")) - 1;
    let caps_get_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let g = caps.get(0);", "get"),
            None,
        )
        .unwrap();
    assert_eq!(caps_get_defs.len(), 1);
    assert_eq!(
        caps_get_defs[0].location.line, impl_get_line,
        "caps.get(0) inside captures_iter closure must normalize &Self::Captures -> &RegexCaps and jump to RegexCaps::get (line {impl_get_line}): {caps_get_defs:?}"
    );

    // 4. Find-Refs on `impl IrPrint<AliasA> for Interner::print` must include ONLY `AliasA`'s `Self::print(t)` and NOT `AliasB`'s `Self::print(t)`!
    let print_a_off = byte_of_sub(lib_src, "fn print(_t: &AliasA)", "print");
    let print_a_refs = engine
        .find_refs_with_overlay(&lib_path, print_a_off, None, None, 100)
        .unwrap();
    let alias_a_call_line = line_of(byte_of_sub(
        lib_src,
        "fn print_debug(t: &AliasA) -> usize {\n        Self::print(t)",
        "Self::print",
    ));
    let alias_b_call_line = line_of(byte_of_sub(
        lib_src,
        "fn print_debug(t: &AliasB) -> usize {\n        Self::print(t)",
        "Self::print",
    ));
    let ref_lines: Vec<u32> = print_a_refs.hits.iter().map(|r| r.line).collect();
    assert!(
        ref_lines.contains(&alias_a_call_line),
        "must find Self::print inside impl IrPrint<AliasA> (line {alias_a_call_line}): {ref_lines:?}"
    );
    assert!(
        !ref_lines.contains(&alias_b_call_line),
        "must NOT match Self::print inside impl IrPrint<AliasB> (line {alias_b_call_line}): {ref_lines:?}"
    );
}

#[test]
fn l1_indirect_derive_stubs_do_not_flood_trait_impls_and_explicit_impls_prioritized() {
    let tmp = TempWs::new("l1_derive_impls_filter");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"derive_filter_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_src = r#"
pub trait Parser: FromArgMatches {
    fn parse() -> Self;
}
pub trait FromArgMatches: Sized {
    fn from_arg_matches() -> Self;
}

#[derive(Parser)]
pub struct CliA;

#[derive(Parser)]
pub struct CliB;

pub struct Manual;
impl FromArgMatches for Manual {
    fn from_arg_matches() -> Self {
        Manual
    }
}
impl Parser for Manual {
    fn parse() -> Self {
        Manual
    }
}

pub fn use_cli() -> CliA {
    CliA::from_arg_matches()
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // 1. `FromArgMatches` trait impls must include ONLY explicit `impl FromArgMatches for Manual`,
    //    NOT indirect L1 cold-start `#[derive(Parser)]` stubs for `CliA`/`CliB`!
    let fam_impls = engine.find_impls("FromArgMatches", ImplFilter::ForTrait, 50);
    assert_eq!(
        fam_impls.len(),
        1,
        "indirect #[derive(Parser)] stubs must not flood `impls FromArgMatches`: {fam_impls:?}"
    );
    assert_eq!(fam_impls[0].self_type, "Manual");

    // 2. Direct `#[derive(Parser)]` IS still reported for `Parser`, and explicit `impl Parser for Manual`
    //    is ordered ahead of derived impls (never starved when `limit` is small).
    let parser_impls_lim1 = engine.find_impls("Parser", ImplFilter::ForTrait, 1);
    assert_eq!(parser_impls_lim1.len(), 1);
    assert_eq!(
        parser_impls_lim1[0].self_type, "Manual",
        "explicit `impl Parser for Manual` must precede derived impls under limit=1: {parser_impls_lim1:?}"
    );
    let parser_impls_all = engine.find_impls("Parser", ImplFilter::ForTrait, 50);
    assert_eq!(
        parser_impls_all.len(),
        3,
        "expected Manual + CliA + CliB: {parser_impls_all:?}"
    );
    assert_eq!(parser_impls_all[0].self_type, "Manual");

    // 3. Tier 2 method/assoc-fn resolution on `CliA::from_arg_matches()` still resolves to
    //    `FromArgMatches::from_arg_matches` via the L1 cold-start stub in the shard!
    let defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "CliA::from_arg_matches()", "from_arg_matches"),
            None,
        )
        .unwrap();
    assert_eq!(
        defs.len(),
        1,
        "expected L1 stub to resolve CliA::from_arg_matches: {defs:?}"
    );
    assert_eq!(defs[0].name, "from_arg_matches");
}

#[test]
fn review_edge_cases_local_refs_impl_self_hover_assoc_bounds_and_use_merge() {
    let tmp = TempWs::new("review-edge-cases");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "edge_app"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();

    let lib_src = r#"pub mod dep {
    pub struct A;
    pub struct B;
    pub struct C;
}

use crate::dep::{A, B};

pub mod inner {
    pub struct Widget<T>(pub T);
}

impl inner::Widget<u32> {
    pub fn make(&self, _x: impl Copy) -> impl core::marker::Sized {
        let _: Self = Self(1);
        struct Nested;
        impl Nested
        where
            Self: Sized,
        {
            fn nested_mk() -> Self {
                Self
            }
        }
        Self(2)
    }
}

pub enum Mode {
    #[doc = "alpha doc"]
    Alpha,
    Beta = 4,
    Gamma,
}

pub struct Boxed<T>(pub T);
impl<T: Copy> Boxed<T> {
    pub fn run<S = inner::Widget<T>>(&self)
    where
        T: Sized,
    {
        let _ = core::marker::PhantomData::<S>;
    }
}

macro_rules! pair_fns {
    () => {
        #[doc = "first doc"]
        pub fn first_gen() {}
        pub fn second_gen() {}
    };
}
pair_fns!();
pub fn call_pair_fns() {
    first_gen();
    second_gen();
}

pub trait MyIter {
    type Item;
}
pub trait MyExt {
    fn ext_ping(&self);
}
pub trait Owner {
    type Inner: MyIter<Item = u32> + MyExt;
}
pub fn use_owner<T: Owner>(x: T::Inner) {
    let _ = x.;
}

pub fn local_refs_cases() {
    macro_rules! kv {
        ($($t:tt)*) => {};
    }
    struct Rec {
        x: i32,
    }
    let _r: Rec = Rec { x: 1 };
    let Rec = 42;
    let _ = Rec;

    const VAL: i32 = 7;
    let _a = VAL;
    kv!(VAL: 1);
    #[allow(non_snake_case)]
    let _b = {
        let VAL = 99;
        kv!(VAL);
        VAL
    };
    mod nested_mod {
        pub fn f() {
            const VAL: i32 = 0;
            let _ = VAL;
        }
    }

    struct Dual {
        v: i32,
    }
    const Dual: i32 = 10;
    let _d: Dual = Dual { v: Dual };
    let _ = (A, B, nested_mod::f);
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // 1. `impl inner::Widget<u32>`: `Self` goto-def focuses `Widget`, NOT `inner`, and
    //    `collect_impl_self_ty_refs_at_cursor` preserves `Self` after `impl Copy` / `-> impl Sized`
    //    while skipping `Self` inside nested `impl Nested where Self: Sized { ... }`.
    let self_off = byte_of_sub(lib_src, "let _: Self = Self(1);", "Self");
    let self_defs = engine
        .goto_def_at_offset(&lib_path, self_off, None)
        .unwrap();
    assert!(
        self_defs.iter().any(|d| d.name == "Widget"),
        "Self in `impl inner::Widget<u32>` must resolve to Widget, not `inner`: {self_defs:?}"
    );
    let self_spans = rsym_resolve::collect_impl_self_ty_refs_at_cursor(lib_src, self_off)
        .expect("impl Self refs");
    let self_texts: Vec<&str> = self_spans
        .iter()
        .map(|&(s, l)| &lib_src[s as usize..(s + l) as usize])
        .collect();
    assert_eq!(
        self_texts,
        vec!["Widget", "Self", "Self", "Self"],
        "must focus Widget + 3 outer Self tokens (after `impl Trait`), skipping nested impl: {self_texts:?}"
    );

    // 2. Enum variant hover with `#[doc = "alpha doc"]` must NOT split discriminant on attr `=`.
    let alpha_off = byte_of_sub(lib_src, "Alpha,", "Alpha");
    let alpha_hover = engine
        .hover_at_offset(&lib_path, alpha_off, None)
        .unwrap()
        .expect("hover Alpha");
    assert_eq!(
        alpha_hover.def.signature, "Alpha = 0",
        "attr `=` must not corrupt enum discriminant hover: {:?}",
        alpha_hover.def.signature
    );

    // 3. Container + item hover with default generic `S = inner::Widget<T>` and existing `where`:
    //    must NOT split `::` into a bound and must NOT emit duplicate `where` clauses.
    let run_off = byte_of_sub(lib_src, "pub fn run<S", "run");
    let run_hover = engine
        .hover_at_offset(&lib_path, run_off, None)
        .unwrap()
        .expect("hover run");
    assert!(
        run_hover.def.signature.contains("S = inner::Widget<T>"),
        "default generic `::` must stay intact: {}",
        run_hover.def.signature
    );
    assert_eq!(
        run_hover.def.signature.matches("where").count(),
        1,
        "must merge into single where clause: {}",
        run_hover.def.signature
    );

    // 4. MBE multi-item expansion must NOT steal `first_gen`'s `#[doc = "first doc"]` onto `second_gen`.
    let first_call_off = byte_of_sub(lib_src, "first_gen();", "first_gen");
    let first_hover = engine
        .hover_at_offset(&lib_path, first_call_off, None)
        .unwrap()
        .expect("hover first_gen");
    assert!(
        first_hover
            .doc
            .as_deref()
            .is_some_and(|d| d.contains("first doc")),
        "first_gen must keep its own doc: {:?}",
        first_hover.doc
    );
    let second_call_off = byte_of_sub(lib_src, "second_gen();", "second_gen");
    let second_hover = engine
        .hover_at_offset(&lib_path, second_call_off, None)
        .unwrap()
        .expect("hover second_gen");
    assert!(
        !second_hover
            .doc
            .as_deref()
            .is_some_and(|d| d.contains("first doc")),
        "second_gen must NOT steal first_gen's #[doc = ...]: {:?}",
        second_hover.doc
    );

    // 5. Associated-type bound with `<Item = u32> + MyExt` must preserve `MyExt` after `=`!
    let dot_off = byte_of_sub(lib_src, "let _ = x.;", ";");
    let comp = engine
        .complete_with_overlay_cancel(&lib_path, dot_off, None, None, 50, None)
        .unwrap();
    assert!(
        comp.items.iter().any(|c| c.label == "ext_ping"),
        "T::Inner bound after `MyIter<Item = u32> + MyExt` must expose ext_ping: {:?}",
        comp.items.iter().map(|c| &c.label).collect::<Vec<_>>()
    );

    // 6. Local item refs: non-unit struct `Rec` signature does not leak body and `let Rec = 42;`
    //    is not counted; `const VAL` skips `kv!(VAL: 1)`, shadowed `kv!(VAL)` after `let VAL = 99`,
    //    and nested `mod nested_mod`; dual-namespace `struct Dual` vs `const Dual` stay isolated!
    let rec_decl_off = byte_of_sub(lib_src, "struct Rec {", "Rec");
    let rec_refs = engine
        .find_refs_at_offset(&lib_path, rec_decl_off, None, 50)
        .unwrap();
    let rec_target = rec_refs.target.as_ref().expect("Rec target");
    assert!(
        !rec_target.signature.contains('{'),
        "local struct sig must not leak body: {}",
        rec_target.signature
    );
    // Expected refs to `struct Rec`: `_r: Rec` and `Rec { x: 1 }` (NOT `let Rec = 42;` or `let _ = Rec;`).
    assert_eq!(
        rec_refs.hits.len(),
        2,
        "non-unit struct Rec must not match bare local `let Rec = 42`: {:?}",
        rec_refs.hits
    );

    let val_decl_off = byte_of_sub(lib_src, "const VAL: i32 = 7;", "VAL");
    let val_refs = engine
        .find_refs_at_offset(&lib_path, val_decl_off, None, 50)
        .unwrap();
    // Only `let _a = VAL;` (excludes `kv!(VAL: 1)`, shadowed `kv!(VAL)`/`VAL`, and `nested_mod::VAL`).
    assert_eq!(
        val_refs.hits.len(),
        1,
        "local const VAL must exclude macro field key, shadowed macro/var use, and nested mod: {:?}",
        val_refs.hits
    );

    let dual_struct_off = byte_of_sub(lib_src, "struct Dual {", "Dual");
    let dual_struct_refs = engine
        .find_refs_at_offset(&lib_path, dual_struct_off, None, 50)
        .unwrap();
    assert_eq!(
        dual_struct_refs.hits.len(),
        2,
        "dual-namespace struct Dual must match `: Dual` and `Dual {{ ... }}` only: {:?}",
        dual_struct_refs.hits
    );

    // 7. Top-level `use crate::dep::{A, B};`: auto-import for already-imported `A` must return `None`
    //    (never emit a duplicate `use`), while `C` merges cleanly into `use crate::dep::{A, B, C};`.
    let root_use_off = byte_of_sub(lib_src, "let _ = (A, B", "A");
    let a_sym = engine
        .search_symbols("A", true, 10)
        .into_iter()
        .find(|s| s.name == "A" && s.kind == "struct")
        .expect("find dep::A");
    let c_sym = engine
        .search_symbols("C", true, 10)
        .into_iter()
        .find(|s| s.name == "C" && s.kind == "struct")
        .expect("find dep::C");
    assert!(
        engine
            .compute_auto_import_edit_at(
                &lib_path,
                rsym_resolve::GlobalDefId {
                    crate_id: a_sym.crate_id,
                    local_def: a_sym.local_def,
                },
                "A",
                root_use_off,
                None,
                None,
            )
            .is_none(),
        "already-imported `crate::dep::A` must not emit duplicate `use`"
    );
    let c_edit = engine
        .compute_auto_import_edit_at(
            &lib_path,
            rsym_resolve::GlobalDefId {
                crate_id: c_sym.crate_id,
                local_def: c_sym.local_def,
            },
            "C",
            root_use_off,
            None,
            None,
        )
        .expect("merge crate::dep::C into `use crate::dep::{A, B};`");
    assert_eq!(c_edit.new_text, "use crate::dep::{A, B, C};");
}

#[test]
fn round2_blanket_ext_enclosing_impl_macro_closure_self_origin_and_local_fields() {
    let tmp = TempWs::new("round2-parity-regressions");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"r2_reg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("src/sub.rs"),
        r#"pub struct Handle {
    pub(crate) inner_val: u32,
}
impl Handle {
    pub fn make() -> Result<Self, ()> {
        Ok(Handle { inner_val: 7 })
    }
}
pub trait BaseColor {
    fn base_cap(&self) -> bool;
}
pub trait WriteColor: BaseColor {
    fn supports_hyperlinks(&self) -> bool;
}
pub struct InnerWriter;
impl BaseColor for InnerWriter {
    fn base_cap(&self) -> bool { true }
}
impl WriteColor for InnerWriter {
    fn supports_hyperlinks(&self) -> bool { true }
}
"#,
    )
    .unwrap();
    let lib_src = r#"mod sub;

pub trait MyWrite {
    fn poll_put(&self) -> u32;
}
pub trait MyWriteExt: MyWrite {
    fn write_all_ext(&self) -> u32 {
        self.poll_put()
    }
}
impl<W: MyWrite + ?Sized> MyWriteExt for W {}

pub struct Sink;
impl MyWrite for Sink {
    fn poll_put(&self) -> u32 { 1 }
}
pub trait PinWrite {
    fn poll_put_pin(self: std::pin::Pin<&mut Self>) -> u32;
}
impl<P: std::ops::DerefMut> PinWrite for std::pin::Pin<P>
where
    P::Target: PinWrite,
{
    fn poll_put_pin(self: std::pin::Pin<&mut Self>) -> u32 { 0 }
}
impl PinWrite for Sink {
    fn poll_put_pin(self: std::pin::Pin<&mut Self>) -> u32 { 42 }
}
pub struct NonSink;

pub struct Handle {
    pub wrong_field: u32,
}

pub struct MyIter<I>(pub I);
pub trait MyStream {
    type Item;
}
pub trait MyStreamExt: MyStream {
    fn map_while<F>(self, _f: F) -> MapWhileOut { MapWhileOut }
}
impl<S: MyStream + ?Sized> MyStreamExt for S {}
impl<I> MyStream for MyIter<I> {
    type Item = I;
}
pub struct MapWhileOut;
impl MapWhileOut {
    pub fn finish_stream(&self) -> u32 { 9 }
}

pub struct Wrapper(sub::InnerWriter);
impl sub::BaseColor for Wrapper {
    fn base_cap(&self) -> bool { self.0.base_cap() }
}
impl sub::WriteColor for Wrapper {
    fn supports_hyperlinks(&self) -> bool {
        let w = &self.0;
        w.supports_hyperlinks() && w.base_cap()
    }
}

pub struct WithSelfClosure {
    pub count: u32,
}
impl WithSelfClosure {
    pub fn run(&mut self) -> u32 {
        let f = |this: &mut Self| this.count;
        f(self)
    }
}

pub fn test_blankets_and_origins(s: &mut Sink, ns: &NonSink, it: MyIter<u32>, generic_w: &impl MyWrite) -> u32 {
    let _ = s.write_all_ext();
    let _ = std::pin::Pin::new(&mut *s).poll_put_pin();
    let _ = generic_w.write_all_ext();
    let _ = ns;
    let out = it.map_while(|x| Some(x));
    let _ = out.finish_stream();
    if let Ok(handle) = crate::sub::Handle::make() {
        let _ = handle.inner_val;
    }
    struct LocalFrame {
        vis: u32,
    }
    let mut stack: Vec<LocalFrame> = Vec::new();
    if let Some(parent) = stack.last_mut() {
        let _ = parent.vis;
    }
    let tup = (Sink, 1u32);
    let _ = tup.0.poll_put();
    let val = 42i32;
    let _ = format!("{val}");
    assert!(s.poll_put() == 1);
    0
}

pub fn generic_assoc_bounds<E: MyStream>() {
    let _ = E::Item;
}

macro_rules! mytest {
    ($name:ident, $f:expr) => {};
}

mytest!(case_one, |a: Sink, b: Wrapper| {
    let _ = a.poll_put();
    let _ = b;
});
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world_path = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: true,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_path).unwrap();

    // 1. Blanket extension trait `MyWriteExt::write_all_ext`: works in goto_def AND dot completion
    //    for concrete `Sink` and `impl MyWrite`, and does NOT spam non-implementing `NonSink`.
    let w_def = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "s.write_all_ext()", "write_all_ext"),
            None,
        )
        .unwrap();
    assert_eq!(w_def.len(), 1, "s.write_all_ext() defs: {w_def:?}");
    assert_eq!(w_def[0].name, "write_all_ext");
    let gw_def = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "generic_w.write_all_ext()", "write_all_ext"),
            None,
        )
        .unwrap();
    assert_eq!(
        gw_def.len(),
        1,
        "generic_w.write_all_ext() defs: {gw_def:?}"
    );
    assert_eq!(gw_def[0].name, "write_all_ext");

    let s_dot_src = lib_src.replace("s.write_all_ext()", "s.");
    let s_dot_off = s_dot_src.find("let _ = s.").unwrap() as u32 + 10;
    let s_comp = engine
        .complete_with_overlay_cancel(&lib_path, s_dot_off, Some(&s_dot_src), None, 64, None)
        .unwrap();
    assert!(
        s_comp.items.iter().any(|i| i.label == "write_all_ext"),
        "s. must include blanket MyWriteExt::write_all_ext: {:?}",
        s_comp.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    let ns_dot_src = lib_src.replace("let _ = ns;", "let _ = ns.;");
    let ns_dot_off = ns_dot_src.find("let _ = ns.;").unwrap() as u32 + 11;
    let ns_comp = engine
        .complete_with_overlay_cancel(&lib_path, ns_dot_off, Some(&ns_dot_src), None, 64, None)
        .unwrap();
    assert!(
        !ns_comp.items.iter().any(|i| i.label == "write_all_ext"),
        "NonSink must NOT receive blanket MyWriteExt::write_all_ext: {:?}",
        ns_comp.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    // 2. Non-sysroot `MyStreamExt::map_while` on custom `MyIter<u32>` is NOT hijacked as `core::iter::Iterator`.
    let fin_def = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "out.finish_stream()", "finish_stream"),
            None,
        )
        .unwrap();
    assert_eq!(fin_def.len(), 1, "out.finish_stream() defs: {fin_def:?}");
    assert_eq!(fin_def[0].name, "finish_stream");

    // 3. Enclosing `impl sub::WriteColor for Wrapper` puts `WriteColor` AND supertrait `BaseColor`
    //    into dot-completion scope without explicit `use sub::WriteColor;`.
    let w_dot_src = lib_src.replace("w.supports_hyperlinks()", "w.");
    let w_dot_off = w_dot_src.find("w. && w.base_cap()").unwrap() as u32 + 2;
    let w_comp = engine
        .complete_with_overlay_cancel(&lib_path, w_dot_off, Some(&w_dot_src), None, 64, None)
        .unwrap();
    let w_labels: Vec<&str> = w_comp.items.iter().map(|i| i.label.as_str()).collect();
    assert!(
        w_labels.contains(&"supports_hyperlinks") && w_labels.contains(&"base_cap"),
        "enclosing impl WriteColor must surface WriteColor + supertrait BaseColor in dot completion: {w_labels:?}"
    );

    // 4. Cross-module `crate::sub::Handle::make() -> Result<Self, ()>` stamps `Self` origin so
    //    `handle.inner_val` resolves to `sub::Handle::inner_val` (not root `Handle`).
    let h_def = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "handle.inner_val", "inner_val"),
            None,
        )
        .unwrap();
    assert_eq!(h_def.len(), 1, "handle.inner_val defs: {h_def:?}");
    assert_eq!(h_def[0].name, "inner_val");
    assert!(h_def[0].location.file.ends_with("sub.rs"));

    // 5. Explicit closure param `|this: &mut Self|` resolves `this.count`.
    let c_def = engine
        .goto_def_at_offset(&lib_path, byte_of_sub(lib_src, "this.count", "count"), None)
        .unwrap();
    assert_eq!(c_def.len(), 1, "this.count defs: {c_def:?}");
    assert_eq!(c_def[0].name, "count");

    // 6. Tier-2 inferred block-local struct field `parent.vis` from `stack.last_mut()`.
    let v_def = engine
        .goto_def_at_offset(&lib_path, byte_of_sub(lib_src, "parent.vis", "vis"), None)
        .unwrap();
    assert_eq!(v_def.len(), 1, "parent.vis defs: {v_def:?}");
    assert_eq!(v_def[0].name, "vis");

    // 7. Top-level closure-taking macro `mytest!(case_one, |a: Sink, b: Wrapper| { a.poll_put(); });`.
    let m_def = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "a.poll_put()", "poll_put"),
            None,
        )
        .unwrap();
    assert_eq!(m_def.len(), 1, "mytest! a.poll_put() defs: {m_def:?}");
    assert_eq!(m_def[0].name, "poll_put");

    // 8. Hover inside `assert!(s.poll_put() == 1)` works AND `format!("{val}")` preserves `val: i32`.
    let a_hov = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "assert!(s.poll_put()", "poll_put"),
            None,
        )
        .unwrap()
        .expect("hover on s.poll_put() inside assert!");
    assert_eq!(a_hov.def.name, "poll_put");
    let f_hov = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "format!(\"{val}\")", "val"),
            None,
        )
        .unwrap()
        .expect("hover on {val} inside format!");
    assert_eq!(f_hov.def.signature, "let val: i32");

    // 9. Tuple-index dot completion `tup.0.` (float-token `0.` split).
    let t_dot_src = lib_src.replace("tup.0.poll_put()", "tup.0.");
    let t_dot_off = t_dot_src.find("tup.0.;").unwrap() as u32 + 6;
    let t_comp = engine
        .complete_with_overlay_cancel(&lib_path, t_dot_off, Some(&t_dot_src), None, 64, None)
        .unwrap();
    assert!(
        t_comp.items.iter().any(|i| i.label == "poll_put"),
        "tup.0. must complete Sink::poll_put: {:?}",
        t_comp.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    // 10. Generic param associated path completion `E::|` surfaces `Item` from `E: MyStream`.
    let e_path_src = lib_src.replace("let _ = E::Item;", "let _ = E::;");
    let e_path_off = e_path_src.find("let _ = E::;").unwrap() as u32 + 11;
    let e_comp = engine
        .complete_with_overlay_cancel(&lib_path, e_path_off, Some(&e_path_src), None, 64, None)
        .unwrap();
    assert!(
        e_comp.items.iter().any(|i| i.label == "Item"),
        "E:: must complete MyStream::Item: {:?}",
        e_comp.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    // 11. `Pin::new(&mut *s).poll_put_pin()` resolves to concrete `impl PinWrite for Sink`
    //     (NOT `impl<P> PinWrite for Pin<P>` or trait decl).
    let pin_def = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "Pin::new(&mut *s).poll_put_pin()", "poll_put_pin"),
            None,
        )
        .unwrap();
    assert_eq!(
        pin_def.len(),
        1,
        "Pin::new(&mut *s).poll_put_pin() defs: {pin_def:?}"
    );
    assert!(
        pin_def[0].signature.contains("42")
            || pin_def[0].location.line
                == lib_src[..lib_src.find("impl PinWrite for Sink").unwrap()]
                    .lines()
                    .count() as u32
                    + 2,
        "Pin::new(&mut *s).poll_put_pin() must jump to `impl PinWrite for Sink`: {pin_def:?}"
    );
}

#[test]
fn round2_review_adversarial_macro_pin_blanket_and_assoc_norm() {
    let tmp = TempWs::new("r2-review-adversarial");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "r2_adv"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();

    let hidden_src = r#"pub struct HiddenSlice<'a>(pub &'a [HiddenElem]);
pub struct HiddenElem;
impl HiddenElem {
    pub fn elem_tag(&self) -> u32 { 7 }
}

pub trait MyInterner {
    type Args;
}
pub struct ConcreteInterner;
impl MyInterner for ConcreteInterner {
    type Args = HiddenSlice<'static>;
}

pub enum PatKind<I: MyInterner> {
    Pair(I::Args),
}

pub trait MySvc<Req> {
    type Fut;
    fn call(&mut self, req: Req) -> Self::Fut;
}
pub struct HiddenFut<U>(pub U);
impl<U> HiddenFut<U> {
    pub fn poll_hidden(&self) -> u32 { 9 }
}
pub struct MockSvc<T, U>(pub T, pub U);
impl<T, U> MySvc<T> for MockSvc<T, U> {
    type Fut = HiddenFut<U>;
    fn call(&mut self, _req: T) -> Self::Fut { loop {} }
}
pub struct SpawnSvc<T>(pub T);
impl<T> SpawnSvc<T> {
    pub fn spawn_call<Req>(&mut self, req: Req) -> T::Fut
    where
        T: MySvc<Req>,
    {
        self.0.call(req)
    }
}
"#;
    fs::write(ws.join("src/hidden.rs"), hidden_src).unwrap();

    let lib_src = r#"mod hidden;

use std::pin::Pin;
use hidden::{ConcreteInterner, MockSvc, PatKind, SpawnSvc};

pub struct Dir;
impl Dir {
    pub fn path(&self) -> u32 { 1 }
}

pub struct Alpha;
impl Alpha {
    pub fn one(&self) -> u32 { 1 }
}

pub struct Beta;
impl Beta {
    pub fn two(&self) -> u32 { 2 }
}

pub const FLAG_A: u32 = 1;
pub const FLAG_B: u32 = 2;

macro_rules! ml {
    ($body:expr) => { let _ = $body; };
}
macro_rules! flag_test {
    ($flags:expr, $body:expr) => { let _ = ($flags, $body); };
}
macro_rules! two_closures {
    ($a:expr, $b:expr) => { let _ = ($a, $b); };
}
macro_rules! trailing_test {
    ($name:ident, $body:expr, $extra:expr) => { let _ = ($body, $extra); };
}

ml!(
     |dir_ml: Dir| { dir_ml.path(); }
);

flag_test!(FLAG_A | FLAG_B, |dir_fl: Dir| { dir_fl.path(); });

two_closures!(|a_tc: Alpha| { a_tc.one(); }, |b_tc: Beta| { b_tc.two(); });

trailing_test!(case_trail, |dir_tr: Dir| { dir_tr.path(); }, 123);

pub trait GenericPinTrait {
    fn poll_with_cb<F: Fn()>(self: Pin<&mut Self>, f: F) -> u32;
}
pub struct PinTarget;
impl GenericPinTrait for PinTarget {
    fn poll_with_cb<F: Fn()>(self: Pin<&mut Self>, _f: F) -> u32 { 11 }
}
impl<P: core::ops::DerefMut<Target: GenericPinTrait>> GenericPinTrait for Pin<P> {
    fn poll_with_cb<F: Fn()>(self: Pin<&mut Self>, _f: F) -> u32 { 22 }
}

pub trait BaseRead {}
pub trait SubRead: BaseRead {}
pub trait BaseReadExt: BaseRead {
    fn base_ext_read(&self) -> u32 { 1 }
}
impl<R: BaseRead> BaseReadExt for R {}

pub trait Marker {}
pub trait OnlyWhenOpt {
    fn opt_only_method(&self) -> u32 { 1 }
}
impl<T> OnlyWhenOpt for T where Option<T>: Marker {}

pub trait Rel<Rhs> {}
pub trait SelfRelExt {
    fn self_rel_method(&self) -> u32 { 1 }
}
impl<T: Rel<T>> SelfRelExt for T {}

pub trait ByteSink {}
pub trait ByteSinkExt {
    fn byte_sink_write(&self) -> u32 { 1 }
}
impl<W: ByteSink> ByteSinkExt for W {}
impl ByteSink for Vec<u8> {}

pub struct Plain;
impl Rel<u32> for Plain {}

pub trait FromSliceTrait: Sized {
    fn from_slice_val(s: &str) -> Result<Self, ()>;
}
impl FromSliceTrait for &str {
    fn from_slice_val(s: &str) -> Result<Self, ()> { Ok(s) }
}

pub trait UnnormSliceLike: Sized {
    type Item;
    fn get_item(self, idx: usize) -> Option<Self::Item> {
        let _ = idx;
        None
    }
}
pub struct UnnormTarget;
impl UnnormTarget {
    pub fn unnorm_probe(self) -> u32 { 7 }
}
pub struct UnnormHolder;
pub fn check_unnorm_assoc_refs(h: UnnormHolder) {
    // `UnnormHolder` has no explicit `impl UnnormSliceLike` in source (e.g. macro-generated),
    // so `h.get_item(0)` stays `Option<Self::Item>`; calling `it.unnorm_probe()` MUST NOT be
    // silently dropped as `Mismatched` during `find_references` on `UnnormTarget::unnorm_probe`!
    let _ = UnnormSliceLike::get_item(h, 0).and_then(|it| Some(it.unnorm_probe()));
}

pub enum VariantFieldEnum {
    Named { vfield: u32 },
}
pub struct DotHolder {
    pub vfield: u32,
}
pub fn check_variant_field_refs(e: VariantFieldEnum, d: DotHolder) -> u32 {
    let _ = d.vfield;
    match e {
        VariantFieldEnum::Named { vfield } => vfield,
    }
}

pub fn check_all<R: SubRead>(
    r: R,
    plain: Plain,
    bytes: Vec<u8>,
    strings: Vec<String>,
    mut target: PinTarget,
    k: PatKind<ConcreteInterner>,
    mut svc: SpawnSvc<MockSvc<u32, u64>>,
) {
    let _ = Pin::new(&mut target).poll_with_cb(|| {});
    let _ = Pin::new(&mut target).as_mut();
    let _ = r.base_ext_read();
    let _ = plain;
    let _ = bytes;
    let _ = strings;
    match k {
        PatKind::Pair(args) => {
            for elem in args.0 {
                let _ = elem.elem_tag();
            }
        }
    }
    let fut = svc.spawn_call(42u32);
    let _ = fut.poll_hidden();
    let parsed = <&str>::from_slice_val("hi").unwrap();
    let _ = parsed;
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world_path = tmp.0.join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir,
        include_std: true,
        threads: 2,
        ..Default::default()
    };
    index_workspace(&opts).expect("index r2_adv");
    let engine = NavEngine::open(&world_path).expect("open r2_adv");

    // 1. Multi-line short closure macro (`ml!(\n     |dir_ml: Dir| ...)` where `\n` sits at offset 4 < 7!)
    //    preserves BOTH exact line numbers (no `\n` overwritten) AND method def!
    let expected_ml_line = lib_src[..lib_src.find("|dir_ml: Dir|").unwrap()]
        .bytes()
        .filter(|&b| b == b'\n')
        .count() as u32
        + 1;
    let ml_local = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "dir_ml.path()", "dir_ml"),
            None,
        )
        .unwrap();
    assert_eq!(ml_local.len(), 1, "dir_ml local def: {ml_local:?}");
    assert_eq!(
        ml_local[0].location.line, expected_ml_line,
        "multi-line macro unwrap must NOT shift line numbers by overwriting newline: {ml_local:?}"
    );
    let ml_meth = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "dir_ml.path()", "path"),
            None,
        )
        .unwrap();
    assert_eq!(ml_meth.len(), 1);
    assert_eq!(ml_meth[0].name, "path");

    // 2. Bitwise OR in earlier arg (`FLAG_A | FLAG_B`) does NOT hijack closure unwrapping!
    let fl_meth = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "dir_fl.path()", "path"),
            None,
        )
        .unwrap();
    assert_eq!(fl_meth.len(), 1, "flag_test! dir_fl.path(): {fl_meth:?}");
    assert_eq!(fl_meth[0].name, "path");

    // 3. Multi-closure macro unwraps BOTH closure arguments cleanly!
    let tc1 = engine
        .goto_def_at_offset(&lib_path, byte_of_sub(lib_src, "a_tc.one()", "one"), None)
        .unwrap();
    assert_eq!(tc1.len(), 1, "two_closures! a_tc.one(): {tc1:?}");
    assert_eq!(tc1[0].name, "one");
    let tc2 = engine
        .goto_def_at_offset(&lib_path, byte_of_sub(lib_src, "b_tc.two()", "two"), None)
        .unwrap();
    assert_eq!(tc2.len(), 1, "two_closures! b_tc.two(): {tc2:?}");
    assert_eq!(tc2[0].name, "two");

    // 4. Trailing args after closure (`trailing_test!(case_trail, |...| {}, 123)`)!
    let tr_meth = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "dir_tr.path()", "path"),
            None,
        )
        .unwrap();
    assert_eq!(
        tr_meth.len(),
        1,
        "trailing_test! dir_tr.path(): {tr_meth:?}"
    );
    assert_eq!(tr_meth[0].name, "path");

    // 5. `Pin` step-0 guard handles `<F: Fn()>(self: Pin<&mut Self>, ...)` AND preserves `Pin::as_mut`!
    let pin_cb = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(
                lib_src,
                "Pin::new(&mut target).poll_with_cb(|| {})",
                "poll_with_cb",
            ),
            None,
        )
        .unwrap();
    assert_eq!(pin_cb.len(), 1, "poll_with_cb defs: {pin_cb:?}");
    let target_impl_line = lib_src[..lib_src.find("impl GenericPinTrait for PinTarget").unwrap()]
        .lines()
        .count() as u32
        + 2;
    assert_eq!(
        pin_cb[0].location.line, target_impl_line,
        "poll_with_cb must resolve to `impl GenericPinTrait for PinTarget`: {pin_cb:?}"
    );
    let pin_as_mut = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "Pin::new(&mut target).as_mut()", "as_mut"),
            None,
        )
        .unwrap();
    assert_eq!(pin_as_mut.len(), 1, "Pin::as_mut defs: {pin_as_mut:?}");
    assert_eq!(pin_as_mut[0].name, "as_mut");

    // 6. Blanket bound soundness:
    //    - `Plain` must NOT get `opt_only_method` (`where Option<T>: Marker`) or `self_rel_method` (`T: Rel<T>` vs `Rel<u32>`).
    let plain_src = lib_src.replace("let _ = plain;", "let _ = plain.;");
    let plain_off = plain_src.find("let _ = plain.;").unwrap() as u32 + 14;
    let plain_comp = engine
        .complete_with_overlay_cancel(&lib_path, plain_off, Some(&plain_src), None, 64, None)
        .unwrap();
    let plain_labels: Vec<&str> = plain_comp.items.iter().map(|i| i.label.as_str()).collect();
    assert!(
        !plain_labels.contains(&"opt_only_method") && !plain_labels.contains(&"self_rel_method"),
        "unsatisfied compound/self-ref blanket impls must NOT leak into completion: {plain_labels:?}"
    );

    //    - `Vec<u8>` gets `byte_sink_write`, while `Vec<String>` must NOT!
    let bytes_src = lib_src.replace("let _ = bytes;", "let _ = bytes.;");
    let bytes_off = bytes_src.find("let _ = bytes.;").unwrap() as u32 + 14;
    let bytes_comp = engine
        .complete_with_overlay_cancel(&lib_path, bytes_off, Some(&bytes_src), None, 64, None)
        .unwrap();
    assert!(
        bytes_comp
            .items
            .iter()
            .any(|i| i.label == "byte_sink_write"),
        "Vec<u8> must get ByteSinkExt::byte_sink_write"
    );
    let strs_src = lib_src.replace("let _ = strings;", "let _ = strings.;");
    let strs_off = strs_src.find("let _ = strings.;").unwrap() as u32 + 16;
    let strs_comp = engine
        .complete_with_overlay_cancel(&lib_path, strs_off, Some(&strs_src), None, 64, None)
        .unwrap();
    assert!(
        !strs_comp.items.iter().any(|i| i.label == "byte_sink_write"),
        "Vec<String> must NOT falsely satisfy `impl ByteSink for Vec<u8>`"
    );

    //    - Transitive supertrait on generic param `R: SubRead` (`SubRead: BaseRead`) gets `BaseReadExt::base_ext_read`!
    let r_src = lib_src.replace("r.base_ext_read()", "r.");
    let r_off = r_src.find("let _ = r.;").unwrap() as u32 + 10;
    let r_comp = engine
        .complete_with_overlay_cancel(&lib_path, r_off, Some(&r_src), None, 64, None)
        .unwrap();
    assert!(
        r_comp.items.iter().any(|i| i.label == "base_ext_read"),
        "R: SubRead must satisfy BaseReadExt via supertrait BaseRead: {:?}",
        r_comp.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    // 7. Generalized associated-type normalization in enum tuple patterns (`PatKind::Pair(args)` ->
    //    `I::Args` -> `hidden::HiddenSlice` with origin preserved!) and method returns
    //    (`svc.spawn_call(42u32)` -> `T::Fut` -> `hidden::HiddenFut` with origin preserved!).
    let elem_def = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "elem.elem_tag()", "elem_tag"),
            None,
        )
        .unwrap();
    assert_eq!(elem_def.len(), 1, "elem.elem_tag() defs: {elem_def:?}");
    assert_eq!(elem_def[0].name, "elem_tag");

    let fut_def = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "fut.poll_hidden()", "poll_hidden"),
            None,
        )
        .unwrap();
    assert_eq!(fut_def.len(), 1, "fut.poll_hidden() defs: {fut_def:?}");
    assert_eq!(fut_def[0].name, "poll_hidden");

    // 8. Angle-bracketed UFCS trait call `<&str>::from_slice_val("hi").unwrap()` resolves `.unwrap()`!
    let ufcs_def = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "<&str>::from_slice_val(\"hi\").unwrap()", "unwrap"),
            None,
        )
        .unwrap();
    assert_eq!(
        ufcs_def.len(),
        1,
        "<&str>::from_slice_val.unwrap() defs: {ufcs_def:?}"
    );
    assert_eq!(ufcs_def[0].name, "unwrap");

    // 9. Un-normalized associated projection (`Self::Item`) MUST NOT silently miss in `find_references`:
    //    it must report `receiver_type_unresolved` in `incomplete` rather than `Mismatched`!
    let unnorm_off = byte_of_sub(lib_src, "pub fn unnorm_probe(self)", "unnorm_probe");
    let unnorm_refs = engine
        .find_refs_at_offset(&lib_path, unnorm_off, None, 0)
        .unwrap();
    assert!(
        unnorm_refs
            .incomplete
            .iter()
            .any(|s| s == "receiver_type_unresolved"),
        "Self::Item receiver must report honest receiver_type_unresolved, never silently drop: hits={:?}, incomplete={:?}",
        unnorm_refs.hits,
        unnorm_refs.incomplete
    );

    // 10. Enum struct-variant field `find_references` finds `VariantFieldEnum::Named { vfield }`
    //     while rejecting unrelated dot-field access `d.vfield`!
    let vfield_off = byte_of_sub(lib_src, "Named { vfield: u32 }", "vfield");
    let vfield_refs = engine
        .find_refs_at_offset(&lib_path, vfield_off, None, 0)
        .unwrap();
    assert_eq!(
        vfield_refs.hits.len(),
        1,
        "VariantFieldEnum::Named::vfield must match ONLY pattern field, not d.vfield: {:?}",
        vfield_refs.hits
    );
}

#[test]
fn batch3_pin_generic_bound_custom_slice_index_alias_and_completion_regressions() {
    let tmp = TempWs::new("batch3_regressions");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "b3"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();

    let lib_src = r#"
pub mod sub {
    pub(super) fn helper_super() -> u32 { 7 }
    pub struct InnerRec {
        pub rec_field: u32,
    }
}
use sub::*;

pub mod child {
    pub fn use_super_glob() -> u32 {
        super::helper_super()
    }
}

pub trait MyAsyncWrite {
    fn poll_flush_inner(self: core::pin::Pin<&mut Self>) -> u32;
}

pub struct MyBufWriter<W> {
    pub inner: W,
}

impl<W: MyAsyncWrite> MyBufWriter<W> {
    pub fn get_pin_mut(self: core::pin::Pin<&mut Self>) -> core::pin::Pin<&mut W> {
        loop {}
    }
}

impl<W: MyAsyncWrite> MyAsyncWrite for MyBufWriter<W> {
    fn poll_flush_inner(mut self: core::pin::Pin<&mut Self>) -> u32 {
        self.get_pin_mut().poll_flush_inner()
    }
}

#[derive(Clone, Copy)]
pub struct MyMatch {
    pub s: usize,
    pub e: usize,
}

impl core::ops::Index<MyMatch> for [u8] {
    type Output = [u8];
    fn index(&self, m: MyMatch) -> &[u8] {
        &self[m.s..m.e]
    }
}

pub fn slice_custom_index(bytes: &[u8], m: MyMatch) -> usize {
    let buf = &bytes[m];
    buf.len()
}

pub struct MyMap<K, V, S> {
    _p: core::marker::PhantomData<(K, V, S)>,
}
pub struct MyHasher;
pub type FastMap<K, V> = MyMap<K, V, MyHasher>;

pub trait MyBuildHasher {}
impl MyBuildHasher for MyHasher {}

impl<K, V, S: MyBuildHasher> MyMap<K, V, S> {
    pub fn with_default() -> Self {
        loop {}
    }
    pub fn insert_kv(&mut self, _k: K, _v: V) -> Option<V> {
        None
    }
}

pub fn test_alias_default_insert() {
    let mut m = FastMap::with_default();
    let prev = m.insert_kv(1u16, 2u32);
    let _ = prev;
}

pub struct SelfHolder {
    pub recur: Option<Box<Self>>,
}

pub fn local_use_record_field() {
    use crate::sub::InnerRec;
    let _ = InnerRec { rec_field: 1 };
}

pub fn local_struct_dot_completion() {
    struct Shadowed {
        local_toks: usize,
    }
    impl Shadowed {
        fn peek_local(&self) -> usize {
            self.local_toks
        }
    }
}

pub enum GuardEd {
    E2021,
    E2024,
}
pub fn match_guard_path(x: u32, ed: GuardEd) -> u32 {
    match x {
        1 if GuardEd::E2021 == ed => 1,
        _ => 0,
    }
}

pub struct ThinMap;
impl ThinMap {
    pub fn iter(&self) -> u32 { 0 }
}
pub struct OtherSlice;
impl OtherSlice {
    pub fn all() -> &'static [u8] { &[] }
}
pub static GLOBAL_INIT: usize = {
    let _ = OtherSlice::all().iter();
    0
};
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world = tmp.0.join("rsym").join("world.ridx");
    fs::create_dir_all(world.parent().unwrap()).unwrap();
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("global_shards"),
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // 1. `impl<W: MyAsyncWrite> MyBufWriter<W>` called from `impl<W: MyAsyncWrite> MyAsyncWrite for MyBufWriter<W>`!
    let gpm = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(
                lib_src,
                "self.get_pin_mut().poll_flush_inner()",
                "get_pin_mut",
            ),
            None,
        )
        .unwrap();
    assert_eq!(gpm.len(), 1, "BufWriter<W>.get_pin_mut() failed: {gpm:?}");
    assert_eq!(gpm[0].name, "get_pin_mut");

    // 2. Custom `impl Index<MyMatch> for [u8] { type Output = [u8]; }` -> `buf: &[u8]`!
    let buf_hover = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let buf = &bytes[m];", "buf"),
            None,
        )
        .unwrap()
        .expect("buf hover");
    assert_eq!(
        buf_hover.instantiated_type.as_deref(),
        Some("&[u8]"),
        "custom slice Index<MyMatch> must yield &[u8], got: {:?}",
        buf_hover.instantiated_type
    );

    // 3. `FastMap::with_default()` (type alias fixing trailing S = MyHasher while K, V remain unbound)!
    let prev_hover = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let prev = m.insert_kv", "prev"),
            None,
        )
        .unwrap()
        .expect("prev hover");
    assert_eq!(
        prev_hover.instantiated_type.as_deref(),
        Some("Option<u32>"),
        "FastMap::with_default().insert_kv(1u16, 2u32) must infer Option<u32>, got: {:?}",
        prev_hover.instantiated_type
    );

    // 4. `Self` inside `struct SelfHolder` navigates to `SelfHolder`!
    let self_def = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "Option<Box<Self>>", "Self"),
            None,
        )
        .unwrap();
    assert_eq!(self_def.len(), 1, "Self in struct field defs: {self_def:?}");
    assert_eq!(self_def[0].name, "SelfHolder");

    // 5. Function-local `use crate::sub::InnerRec;` in record literal field `rec_field`!
    let rec_def = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "InnerRec { rec_field: 1 }", "rec_field"),
            None,
        )
        .unwrap();
    assert_eq!(rec_def.len(), 1, "local-use record field defs: {rec_def:?}");
    assert_eq!(rec_def[0].name, "rec_field");

    // 6. `super::|` glob re-export of `pub(super) fn helper_super`!
    let sup_src = lib_src.replace("super::helper_super()", "super::");
    let sup_off = sup_src.find("super::").unwrap() as u32 + 7;
    let sup_comp = engine
        .complete_with_overlay_cancel(&lib_path, sup_off, Some(&sup_src), None, 64, None)
        .unwrap();
    assert!(
        sup_comp.items.iter().any(|i| i.label == "helper_super"),
        "super:: must expose pub(super) item via `use sub::*`: {:?}",
        sup_comp.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    // 7. Empty-prefix `GuardEd::|` inside `MATCH_GUARD` (`1 if GuardEd:: == ed`)!
    let mg_src = lib_src.replace("1 if GuardEd::E2021 == ed", "1 if GuardEd:: == ed");
    let mg_off = mg_src.find("GuardEd::").unwrap() as u32 + 9;
    let mg_comp = engine
        .complete_with_overlay_cancel(&lib_path, mg_off, Some(&mg_src), None, 64, None)
        .unwrap();
    assert!(
        mg_comp.items.iter().any(|i| i.label == "E2021"),
        "GuardEd:: in match guard must complete variants: {:?}",
        mg_comp.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    // 8. Function-local struct dot completion (`self.|` inside `impl Shadowed` inside fn body)!
    let loc_src = lib_src.replace("self.local_toks", "self.");
    let loc_off = loc_src.find("self.\n").unwrap() as u32 + 5;
    let loc_comp = engine
        .complete_with_overlay_cancel(&lib_path, loc_off, Some(&loc_src), None, 64, None)
        .unwrap();
    assert!(
        loc_comp.items.iter().any(|i| i.label == "local_toks")
            && loc_comp.items.iter().any(|i| i.label == "peek_local"),
        "local struct self. must complete local fields & methods: {:?}",
        loc_comp.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    // 9. Item-level `static` initializer `OtherSlice::all().iter()` must NOT be a FP for `ThinMap::iter`!
    let tm_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "pub fn iter(&self)", "iter"),
            None,
            50,
        )
        .unwrap();
    assert!(
        tm_refs.hits.is_empty(),
        "static OtherSlice::all().iter() must NOT match ThinMap::iter: {:?}",
        tm_refs.hits
    );
}

#[test]
fn batch4_utf8_completion_opaque_impl_select_clone_and_blanket_assoc_regressions() {
    let tmp = TempWs::new("batch4_regressions");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"b4_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_src = r#"// Café À non-ASCII header before pub(crate) use!
pub mod sub {
    pub struct HighlightKind;
    pub struct Cmd;
    impl Cmd {
        pub fn render_help(&self) -> u64 { 7 }
    }
    pub trait CmdFactory {
        fn command() -> Cmd;
    }
}
pub(crate) use crate::sub::HighlightKind as _;

pub mod fixture {
    pub trait WithFixture: Default {
        fn with_files(_s: &str) -> Self { Self::default() }
    }
    impl<DB: Default> WithFixture for DB {}
}

pub trait Matcher {
    type Captures;
    fn find_iter<F: FnMut(&Self::Captures) -> bool>(&self, f: F);
}

pub trait SinkError {
    fn error_io() -> Self;
}
pub trait Sink {
    type Error: SinkError;
}
pub fn use_sink_err<S: Sink>() -> S::Error {
    S::Error::error_io()
}

pub fn use_ufcs<T: sub::CmdFactory>() -> u64 {
    let h = <T as sub::CmdFactory>::command().render_help();
    h
}

pub struct Tx<T>(core::marker::PhantomData<T>);
impl<T> Clone for Tx<T> {
    fn clone(&self) -> Self { Tx(core::marker::PhantomData) }
}
impl<T> Tx<T> {
    pub fn send(&self, _v: T) {}
}
pub struct Rx<T>(core::marker::PhantomData<T>);
impl<T> Rx<T> {
    pub fn recv(&self) -> Option<T> { None }
}
pub fn make_chan<T>() -> (Tx<T>, Rx<T>) {
    (Tx(core::marker::PhantomData), Rx(core::marker::PhantomData))
}
pub fn use_cloned_chan() -> Option<u32> {
    let (tx, rx) = make_chan();
    let tx = tx.clone();
    tx.send(42u32);
    let got = rx.recv();
    got
}

pub trait MyWrite {}
impl MyWrite for Vec<u8> {}
pub struct JsonWriter<W>(W);
impl<W: MyWrite> JsonWriter<W> {
    pub fn build(w: W) -> Self { JsonWriter(w) }
}
pub fn write_into<W: MyWrite>(_w: &mut W) {}
pub fn use_vec_macro_arg() -> JsonWriter<Vec<u8>> {
    let mut w = Vec::new();
    write_into(&mut w);
    let _ = w;
    JsonWriter::build(vec![])
}

pub trait LocalParserTrait {
    fn parse_it(&self) -> u16;
}
pub fn use_local_enum_ctor() -> u16 {
    #[derive(LocalParserTrait)]
    enum LocalOpt {
        Cmd1(u32),
    }
    let opt = LocalOpt::Cmd1(7);
    opt.parse_it()
}

pub trait MyStream {
    type Item;
}
pub trait MyFuture {
    type Output;
}
pub struct Next<St>(St);
impl<St: MyStream> MyFuture for Next<St> {
    type Output = Option<St::Item>;
}
pub struct Payload;
pub fn make_stream() -> impl MyStream<Item = Payload> {
    struct Dummy;
    impl MyStream for Dummy { type Item = Payload; }
    Dummy
}
pub fn next_of<St: MyStream>(st: St) -> Next<St> { Next(st) }
pub fn poll_my<F: MyFuture>(_f: F) -> F::Output { loop {} }
pub fn use_opaque_stream() {
    let st = make_stream();
    let nxt = next_of(st);
    let out = poll_my(nxt);
    let _ = out;
}

pub async fn ready_u32() -> u32 { 1 }
pub async fn use_select_macro() {
    let picked = select! {
        v = ready_u32() => v,
        else => 0u32,
    };
    let _ = picked;
}

#[derive(Default)]
pub struct TestDb;
impl TestDb {
    pub fn ping(&self) -> bool { true }
}
pub mod test_use {
    use super::fixture::WithFixture;
    use super::TestDb;
    pub fn run() -> bool {
        let db = TestDb::with_files("fixture");
        let ok = db.ping();
        ok
    }
}
pub fn utf8_comp_anchor() {
    let _ = crate::sub::HighlightKind;
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world = tmp.0.join("rsym").join("world.ridx");
    fs::create_dir_all(world.parent().unwrap()).unwrap();
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("global_shards"),
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // 1. UTF-8 non-ASCII comment before `pub(crate) use` must NOT panic during path completion!
    let utf8_src = lib_src.replace("crate::sub::HighlightKind;", "crate::sub::;");
    let utf8_off = utf8_src.find("crate::sub::;").unwrap() as u32 + 12;
    let utf8_comp = engine
        .complete_with_overlay_cancel(&lib_path, utf8_off, Some(&utf8_src), None, 64, None)
        .unwrap();
    assert!(
        utf8_comp.items.iter().any(|i| i.label == "HighlightKind"),
        "UTF-8 file crate::sub:: must complete HighlightKind without panicking: {:?}",
        utf8_comp.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    // 2. `F: FnMut(&Self::|) -> bool` must NOT treat `&Self::|` as a trait bound!
    let fnmut_src = lib_src.replace("&Self::Captures", "&Self::");
    let fnmut_off = fnmut_src.find("&Self::").unwrap() as u32 + 7;
    let fnmut_comp = engine
        .complete_with_overlay_cancel(&lib_path, fnmut_off, Some(&fnmut_src), None, 64, None)
        .unwrap();
    assert!(
        fnmut_comp.items.iter().any(|i| i.label == "Captures"),
        "FnMut(&Self::|) must complete Captures: {:?}",
        fnmut_comp
            .items
            .iter()
            .map(|i| &i.label)
            .collect::<Vec<_>>()
    );

    // 3. 2-segment `S::Error::|` associated-type bound completion!
    let sink_src = lib_src.replace("S::Error::error_io()", "S::Error::");
    let sink_off = sink_src.find("S::Error::").unwrap() as u32 + 10;
    let sink_comp = engine
        .complete_with_overlay_cancel(&lib_path, sink_off, Some(&sink_src), None, 64, None)
        .unwrap();
    assert!(
        sink_comp.items.iter().any(|i| i.label == "error_io"),
        "S::Error::| must complete SinkError::error_io: {:?}",
        sink_comp.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    // 4. Cross-mod UFCS `<T as sub::CmdFactory>::command().render_help()` origin stamping!
    let ufcs_hover = engine
        .hover_at_offset(&lib_path, byte_of_sub(lib_src, "let h = <T", "h"), None)
        .unwrap()
        .expect("ufcs hover");
    assert_eq!(
        ufcs_hover.instantiated_type.as_deref(),
        Some("u64"),
        "cross-mod UFCS `<T as sub::CmdFactory>::command().render_help()` must infer u64: {:?}",
        ufcs_hover.instantiated_type
    );

    // 5. `let tx = tx.clone(); tx.send(42u32);` must refine shadowed `tx`, outer `tx`, AND `rx`!
    let got_hover = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let got = rx.recv()", "got"),
            None,
        )
        .unwrap()
        .expect("got hover");
    assert_eq!(
        got_hover.instantiated_type.as_deref(),
        Some("Option<u32>"),
        "tx.clone() backprop must refine sibling rx to Rx<u32>: {:?}",
        got_hover.instantiated_type
    );

    // 6. `Next<impl MyStream<Item = Payload>>` normalizes `<Next<...> as MyFuture>::Output` -> `Option<Payload>`!
    let out_hover = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let out = poll_my(nxt)", "out"),
            None,
        )
        .unwrap()
        .expect("out hover");
    assert_eq!(
        out_hover.instantiated_type.as_deref(),
        Some("Option<Payload>"),
        "Next<impl MyStream<Item = Payload>> must normalize Output to Option<Payload>: {:?}",
        out_hover.instantiated_type
    );

    // 7. `select!` arm body inference (`v = ready_u32() => v` -> `u32`)!
    let sel_hover = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let picked = select!", "picked"),
            None,
        )
        .unwrap()
        .expect("select hover");
    assert_eq!(
        sel_hover.instantiated_type.as_deref(),
        Some("u32"),
        "select! macro must infer u32: {:?}",
        sel_hover.instantiated_type
    );

    // 8. Blanket trait static assoc fn `TestDb::with_files(...)` Go-to-Def AND type inference!
    let wf_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "TestDb::with_files(\"fixture\")", "with_files"),
            None,
        )
        .unwrap();
    assert_eq!(
        wf_defs.len(),
        1,
        "TestDb::with_files Go-to-Def: {wf_defs:?}"
    );
    assert_eq!(wf_defs[0].name, "with_files");
    let db_hover = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let ok = db.ping()", "ok"),
            None,
        )
        .unwrap()
        .expect("db ping hover");
    assert_eq!(
        db_hover.instantiated_type.as_deref(),
        Some("bool"),
        "TestDb::with_files().ping() must infer bool: {:?}",
        db_hover.instantiated_type
    );

    // 9. `JsonWriter::build(vec![])`, `let mut w = Vec::new(); write_into(&mut w);`, and
    // function-local enum tuple-variant `LocalOpt::Cmd1(7).parse_it()` all infer cleanly!
    let local_enum_hover = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let opt = LocalOpt::Cmd1", "opt"),
            None,
        )
        .unwrap()
        .expect("local opt hover");
    assert_eq!(
        local_enum_hover.instantiated_type.as_deref(),
        Some("LocalOpt"),
        "local enum tuple variant constructor must infer LocalOpt: {:?}",
        local_enum_hover.instantiated_type
    );
    let stats = engine
        .analysis_stats(&rsym_resolve::AnalysisStatsOptions::default())
        .unwrap();
    assert_eq!(
        stats.types.partially_unknown, 0,
        "vec![] and local Vec::new() args must be concretely refined (0 partially_unknown): {:#?}",
        stats.failures
    );
    assert_eq!(
        stats.types.unknown, 0,
        "all expressions in batch4/batch5 fixture must be typed: {:#?}",
        stats.failures
    );
}

#[test]
fn round3_review_overlay_cfg_macro_select_def_deref_path_alias_field_try_sink_and_macro_refs() {
    let tmp = TempWs::new("round3_review_fixes");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"r3_rev\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_src = r#"macro_rules! cfg_active_items {
    ($($item:item)*) => {
        $(
            #[cfg(any(unix, windows))]
            $item
        )*
    }
}

macro_rules! cfg_inactive_items {
    ($($item:item)*) => {
        $(
            #[cfg(any())]
            $item
        )*
    }
}

pub mod wrapped {
    cfg_active_items! {
        pub struct Reg {
            pub handle: u32,
        }
        impl Reg {
            pub fn active_ping(&self) -> u32 { self.handle }
        }
    }
    cfg_inactive_items! {
        impl Reg {
            pub fn ghost_inactive(&self) -> u32 { 0 }
        }
    }
    pub fn probe_reg(r: &Reg) -> u32 {
        r.active_ping()
    }
}

pub struct FileId;
pub struct InFileWrapper<K, T> {
    pub file_id: K,
    pub value: T,
}
pub type InFile<T> = InFileWrapper<FileId, T>;
pub struct SyntaxNode;
impl SyntaxNode {
    pub fn kind_code(&self) -> u16 { 9 }
}
pub fn generic_alias_field(f: InFile<SyntaxNode>) -> u16 {
    let code = f.value.kind_code();
    code
}

pub fn pathbuf_join_without_path_import() {
    let d = std::env::temp_dir().join("sub");
    let _ = d;
}

pub fn parse_generic<T>() -> Result<T, (u32, String)> {
    loop {}
}
pub fn try_tuple_err_expected() -> Result<u64, (u32, String)> {
    let v: u64 = parse_generic()?;
    Ok(v)
}

pub fn call_generic_fn_slice<F>(build: F) -> usize
where
    F: Fn(&[u32], bool) -> usize,
{
    build(&[], true)
}

pub trait MySink<Item> {
    type Error;
}
pub trait MySinkExt<Item>: MySink<Item> {
    fn send_item(&mut self, item: Item) -> SendFut<Self, Item>
    where
        Self: Sized;
}
pub struct SendFut<Si, Item>(core::marker::PhantomData<(Si, Item)>);
impl<Si: MySink<Item>, Item> core::future::Future for SendFut<Si, Item> {
    type Output = Result<(), Si::Error>;
    fn poll(
        self: core::pin::Pin<&mut Self>,
        _cx: &mut core::task::Context<'_>,
    ) -> core::task::Poll<Self::Output> {
        loop {}
    }
}
impl<T: MySink<Item>, Item> MySinkExt<Item> for T {
    fn send_item(&mut self, _item: Item) -> SendFut<Self, Item> {
        SendFut(core::marker::PhantomData)
    }
}
pub struct Bytes;
pub struct MyErr;
pub async fn use_sink_ext(mut out: impl MySink<Bytes, Error = MyErr>) -> Result<(), MyErr> {
    let res = out.send_item(Bytes).await;
    res
}

pub struct MyJoinSet<T>(core::marker::PhantomData<T>);
impl<T> MyJoinSet<T> {
    pub fn new() -> Self { MyJoinSet(core::marker::PhantomData) }
    pub fn spawn_fut<F>(&mut self, _f: F)
    where
        F: core::future::Future<Output = T>,
    {
    }
}
pub async fn use_joinset_backprop() {
    let mut set = MyJoinSet::new();
    set.spawn_fut(async { 42u32 });
    let _ = set;
}

pub struct State {
    pub counter: u32,
}
impl State {
    pub fn bump(&mut self) {}
}
pub fn select_arm_nav(state: &mut State) {
    select! {
        recv(ch) -> _ => {
            state.counter = state.counter + 1;
            state.bump();
        }
    }
}

pub fn nested_block_local_struct() {
    if true {
        struct LocalFrame {
            has_self: bool,
        }
        let frame = LocalFrame { has_self: true };
        let _ = frame.has_self;
    }
}

pub trait DecoderTrait {
    fn decode_it(&mut self) -> u32;
}
pub struct BytesDec;
impl BytesDec {
    pub fn new() -> Self { BytesDec }
}
impl DecoderTrait for BytesDec {
    fn decode_it(&mut self) -> u32 { 7 }
}
pub fn test_macro_tt_concrete_trait_ref() {
    let mut dec = BytesDec::new();
    assert_eq!(7, dec.decode_it());
}

pub struct ArenaLike;
impl ArenaLike {
    pub fn intern_items(&self) -> u32 { 0 }
}
macro_rules! wire_intern {
    ($ty:ident, $meth:ident) => {
        impl $ty {
            pub fn run_wire(&self, a: &ArenaLike) -> u32 { a.$meth() }
        }
    };
}
pub struct WireTarget;
wire_intern!(WireTarget, intern_items);

pub fn test_local_enum_variant_refs() -> u32 {
    enum LocalTarget {
        Slice(u32),
        Other,
    }
    let x = LocalTarget::Slice(42);
    match x {
        LocalTarget::Slice(v) => v,
        LocalTarget::Other => 0,
    }
}

pub mod raw_atom {
    pub struct GenericAtom<T>(pub T);
    pub type SameAtom = GenericAtom<usize>;
    impl SameAtom {
        pub fn swap_val(&self, v: usize) -> usize { v }
    }
}
pub mod wrap_atom {
    pub struct SameAtom(pub crate::raw_atom::SameAtom);
    impl SameAtom {
        pub fn unsync_peek(&self) -> usize { self.0.0 }
    }
    impl core::ops::Deref for SameAtom {
        type Target = crate::raw_atom::SameAtom;
        fn deref(&self) -> &Self::Target { &self.0 }
    }
}
pub fn test_same_named_deref_dot(a: &wrap_atom::SameAtom) -> usize {
    a.swap_val(1)
}
pub type SelfRefAlias = &'static SelfRefAlias;
pub type CyclicBoxAlias = Box<CyclicBoxAlias>;
pub fn test_cyclic_alias_never_overflows(a: SelfRefAlias, b: CyclicBoxAlias) {
    let _ = (a, b);
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world = tmp.0.join("rsym").join("world.ridx");
    fs::create_dir_all(world.parent().unwrap()).unwrap();
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("global_shards"),
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // 1. Generic `TypeAlias` field access (`InFile<SyntaxNode>.value.kind_code()` -> `u16`).
    let code_h = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let code = f.value", "code"),
            None,
        )
        .unwrap()
        .expect("code hover");
    assert_eq!(code_h.instantiated_type.as_deref(), Some("u16"));

    // 2. `std::env::temp_dir().join("sub")` resolves `Path::join` even without `use std::path::Path`.
    let join_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "temp_dir().join(\"sub\")", "join"),
            None,
        )
        .unwrap();
    assert_eq!(
        join_defs.len(),
        1,
        "PathBuf::join without Path import: {join_defs:?}"
    );
    assert_eq!(join_defs[0].name, "join");

    // 3. `let v: u64 = parse_generic()?;` unifies `Result<T, (u32, String)>` against `Result<u64, _>`.
    let v_h = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let v: u64 = parse_generic", "v"),
            None,
        )
        .unwrap()
        .expect("v hover");
    assert_eq!(v_h.instantiated_type.as_deref(), Some("u64"));

    // 4. `MySinkExt<Item>::send_item` binds parent trait param `Item = Bytes` & normalizes `.await`!
    let sink_h = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let res = out.send_item", "res"),
            None,
        )
        .unwrap()
        .expect("sink res hover");
    assert_eq!(
        sink_h.instantiated_type.as_deref(),
        Some("Result<(), MyErr>")
    );

    // 5. `MyJoinSet::new()` refined via `spawn_fut(async { 42u32 })` -> `MyJoinSet<u32>`!
    let set_h = engine
        .hover_at_offset(&lib_path, byte_of_sub(lib_src, "let _ = set;", "set"), None)
        .unwrap()
        .expect("set hover");
    assert_eq!(set_h.instantiated_type.as_deref(), Some("MyJoinSet<u32>"));

    // 6. `select! { recv(ch) -> _ => { state.counter ...; state.bump(); } }` Go-to-Def!
    let cnt_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "state.counter = ", "counter"),
            None,
        )
        .unwrap();
    assert_eq!(cnt_defs.len(), 1, "select! field Go-to-Def: {cnt_defs:?}");
    assert_eq!(cnt_defs[0].name, "counter");
    let bump_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "state.bump();", "bump"),
            None,
        )
        .unwrap();
    assert_eq!(
        bump_defs.len(),
        1,
        "select! method Go-to-Def: {bump_defs:?}"
    );
    assert_eq!(bump_defs[0].name, "bump");

    // 7. Nested-block function-local struct dot completion (`frame.|` inside `if true { ... }`)!
    let nl_src = lib_src.replace("let _ = frame.has_self;", "let _ = frame.;");
    let nl_off = nl_src.find("let _ = frame.;").unwrap() as u32 + 14;
    let nl_comp = engine
        .complete_with_overlay_cancel(&lib_path, nl_off, Some(&nl_src), None, 64, None)
        .unwrap();
    assert!(
        nl_comp.items.iter().any(|i| i.label == "has_self"),
        "nested-block local struct dot completion must include has_self: {:?}",
        nl_comp.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    // 8. DirtyOverlay `cfg_*!` item-wrapper macro unwrapping (active included, inactive excluded)!
    let ov_src = lib_src.replace("r.active_ping()", "r.");
    let ov_off = ov_src.find("r.\n").unwrap() as u32 + 2;
    let mut ov = rsym_resolve::DirtyOverlay::default();
    let of = engine
        .parse_overlay_file(&lib_path, std::sync::Arc::from(ov_src.as_str()))
        .expect("overlay file");
    ov.insert(of);
    let ov_comp = engine
        .complete_with_overlay_cancel(&lib_path, ov_off, Some(&ov_src), Some(&ov), 64, None)
        .unwrap();
    assert!(
        ov_comp.items.iter().any(|i| i.label == "active_ping")
            && ov_comp.items.iter().any(|i| i.label == "handle"),
        "DirtyOverlay must unwrap active cfg_active_items! members: {:?}",
        ov_comp.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );
    assert!(
        !ov_comp.items.iter().any(|i| i.label == "ghost_inactive"),
        "DirtyOverlay must NOT expose #[cfg(any())] cfg_inactive_items! members: {:?}",
        ov_comp.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    // 9. Macro-TT concrete trait-impl Find-Refs (`assert_eq!(7, dec.decode_it())`)!
    let dec_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "fn decode_it(&mut self) -> u32;", "decode_it"),
            None,
            50,
        )
        .unwrap();
    assert!(
        dec_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("assert_eq!(7, dec.decode_it())")),
        "Find-Refs on trait DecoderTrait::decode_it must match concrete impl inside assert_eq!: {:?}",
        dec_refs.hits
    );

    // 10. `F: Fn(&[u32], bool)` propagates `&[u32]` into `build(&[], true)` (0 partially_unknown)!
    let stats = engine
        .analysis_stats(&rsym_resolve::AnalysisStatsOptions::default())
        .unwrap();
    assert_eq!(
        stats.types.partially_unknown, 0,
        "build(&[], true) must not produce partially_unknown `&[_]`: {:#?}",
        stats.failures
    );

    // 11. Bare ident argument passed to item-level macro (`wire_intern!(WireTarget, intern_items);`)
    //     for inherent method `intern_items(&self)` reports honest `macro_unexpanded` (no silent miss!).
    let intern_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "pub fn intern_items(&self)", "intern_items"),
            None,
            50,
        )
        .unwrap();
    assert!(
        intern_refs
            .incomplete
            .iter()
            .any(|r| r == "macro_unexpanded"),
        "bare ident macro arg must report honest macro_unexpanded (no silent miss): {:?}",
        intern_refs
    );

    // 12. Function-local enum variant (`LocalTarget::Slice`) Find-Refs finds all local uses.
    let slice_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "Slice(u32),", "Slice"),
            None,
            50,
        )
        .unwrap();
    assert_eq!(
        slice_refs.target.as_ref().map(|t| t.kind.as_str()),
        Some("variant"),
        "local enum variant must resolve target: {slice_refs:?}"
    );
    assert_eq!(
        slice_refs.hits.len(),
        2,
        "expected both LocalTarget::Slice uses: {:?}",
        slice_refs.hits
    );

    // 13. Same-named Deref wrapper (`wrap_atom::SameAtom -> raw_atom::SameAtom` where
    //     `type SameAtom = GenericAtom<usize>; impl SameAtom { fn swap_val }`, mirroring
    //     Rust 1.100+ `tokio::loom::AtomicUsize -> core::sync::atomic::AtomicUsize = Atomic<usize>`)
    //     must resolve BOTH Go-to-Def AND dot completion!
    let swap_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "a.swap_val(1)", "swap_val"),
            None,
        )
        .unwrap();
    assert_eq!(
        swap_defs.len(),
        1,
        "Deref through type-alias inherent impl must resolve Go-to-Def: {swap_defs:?}"
    );
    assert_eq!(swap_defs[0].name, "swap_val");
    let atom_src = lib_src.replace("a.swap_val(1)", "a.");
    let atom_off = atom_src.find("a.\n").unwrap() as u32 + 2;
    let atom_comp = engine
        .complete_with_overlay_cancel(&lib_path, atom_off, Some(&atom_src), None, 64, None)
        .unwrap();
    assert!(
        atom_comp.items.iter().any(|i| i.label == "swap_val")
            && atom_comp.items.iter().any(|i| i.label == "unsync_peek"),
        "same-named Deref wrapper dot completion must include both wrapper & alias-impl inner methods: {:?}",
        atom_comp.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    // 14. Self-referential / cyclic type aliases in `lower_type_expr_with_param_bounds` never
    //     overflow the stack (regression guard for `tower-0.5.3`).
    let cyc_src = lib_src.replace("let _ = (a, b);", "let _ = b.;");
    let cyc_off = cyc_src.find("let _ = b.;").unwrap() as u32 + 10;
    let _ = engine
        .complete_with_overlay_cancel(&lib_path, cyc_off, Some(&cyc_src), None, 32, None)
        .unwrap();
}

#[test]
fn round4_local_fields_generic_opaque_prelude_ufcs_collect_and_const_dot_regressions() {
    let tmp = TempWs::new("rsym-round4-regressions");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "r4_demo"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();

    fs::write(
        ws.join("src/sets.rs"),
        r#"pub struct TokenSet(pub u64);
impl TokenSet {
    pub const fn union(self, other: TokenSet) -> TokenSet {
        TokenSet(self.0 | other.0)
    }
}
pub const EXPR_SET: TokenSet = TokenSet(1);
pub const ITEM_SET: TokenSet = TokenSet(2);
"#,
    )
    .unwrap();

    let lib_src = r#"pub mod sets;

pub const COMBINED_SET: u64 = sets::EXPR_SET.union(sets::ITEM_SET).0;

pub trait Folder {
    fn step(&mut self) -> usize;
}

pub fn shift_bound_vars(shift: usize) -> usize {
    struct Shifter {
        current_index: usize,
        shift: usize,
    }
    impl Folder for Shifter {
        fn step(&mut self) -> usize {
            self.current_index += self.shift;
            self.current_index
        }
    }
    let mut s = Shifter {
        current_index: 1,
        shift,
    };
    let Shifter { current_index, .. } = s;
    assert_eq!(s.current_index, current_index);
    {
        struct Shifter {
            current_index: usize,
        }
        let inner = Shifter { current_index: 99 };
        let _ = inner.current_index;
    }
    s.step() + s.current_index
}

pub fn sibling_local_struct_same_field_name() {
    struct Outer {
        inner2: Option<Inner2>,
    }
    struct Inner2 {
        inner2: i32,
    }
    let _o1 = Outer {
        inner2: Some(Inner2 { inner2: 2 }),
    };
    let _o2 = Outer { inner2: None };
}

pub struct Payload {
    pub code: u32,
}
impl Payload {
    pub fn code_val(&self) -> u32 { self.code }
}
impl Clone for Payload {
    fn clone(&self) -> Self { Payload { code: self.code } }
}

pub fn make_opaque_iter<T>(v: T) -> impl Iterator<Item = T> {
    core::iter::once(v)
}

pub fn test_generic_opaque_materialization(p: Payload) -> u32 {
    let mut it = make_opaque_iter(p);
    let first = it.next().unwrap();
    first.code_val()
}

pub fn test_prelude_double_ended_and_exact_size(src: &str, start: usize, it: core::slice::Iter<'_, u32>) -> (Option<char>, usize) {
    let prev = src[..start].chars().next_back();
    let n = it.len();
    (prev, n)
}

pub fn test_ufcs_callable_substitution(items: Vec<Result<Payload, ()>>) -> usize {
    let cloned: Vec<Payload> = items
        .into_iter()
        .filter_map(Result::ok)
        .map(Clone::clone)
        .filter(|e| e.code_val() > 0)
        .collect();
    let mut boxed: Box<[Payload]> = cloned.into_iter().collect::<Box<_>>();
    let first_ref = boxed.first();
    let _ = first_ref.map(|p| p.code_val());
    boxed.len()
}

pub fn test_collect_box_and_tuple_unzip(pairs: Vec<(u32, Payload)>) -> (Box<[u32]>, Vec<Payload>) {
    let (nums, payloads): (Vec<_>, Vec<_>) = pairs.into_iter().collect::<(Vec<_>, Vec<_>)>();
    let boxed_nums = nums.into_iter().collect::<Box<_>>();
    let _ = boxed_nums.len();
    (boxed_nums, payloads)
}

pub fn test_map_while_result_ok(items: Vec<Result<Payload, ()>>) -> u32 {
    let mut sum = 0;
    for entry in items.into_iter().map_while(Result::ok) {
        sum += entry.code_val();
    }
    sum
}

#[proc_macro_derive(MyCustomDerive)]
pub fn derive_my_custom(x: u32) -> u32 {
    x
}

#[derive(MyCustomDerive)]
pub struct UsesCustomDerive;

pub mod other_parser {
    pub struct Parser;
    impl Parser {
        pub fn peek(&self) -> Option<u8> { None }
    }
}

pub fn test_local_parser_self_method_in_macro() -> bool {
    struct Parser { pos: usize }
    impl Parser {
        fn peek(&self) -> Option<usize> { Some(self.pos) }
        fn check(&self) -> bool {
            matches!(self.peek(), Some(0))
        }
    }
    Parser { pos: 0 }.check()
}

pub struct SortEntry {
    pub rank: u32,
}

pub fn sort_slice_by<T>(slice: &mut [T], mut cmp: impl FnMut(&T, &T) -> std::cmp::Ordering) {
    if slice.len() >= 2 {
        let _ = cmp(&slice[0], &slice[1]);
    }
}

pub fn test_free_fn_deref_slice_closure(mut entries: Vec<SortEntry>) {
    sort_slice_by(&mut entries, |a, b| a.rank.cmp(&b.rank));
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world = tmp.0.join("rsym").join("world.ridx");
    fs::create_dir_all(world.parent().unwrap()).unwrap();
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("global_shards"),
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // 1. Function-local struct field Find-Refs (`Shifter::current_index`):
    //    must find all 6 non-decl occurrences (`self.current_index` x2, `Shifter { current_index: 1 }`,
    //    `let Shifter { current_index, .. }`, `assert_eq!(s.current_index, ...)`, `s.current_index`),
    //    while EXCLUDING the inner shadowed `struct Shifter { current_index }`!
    let shifter_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "        current_index: usize,", "current_index"),
            None,
            50,
        )
        .unwrap();
    assert_eq!(
        shifter_refs.target.as_ref().map(|t| t.kind.as_str()),
        Some("field"),
        "local struct field must resolve target: {shifter_refs:?}"
    );
    assert_eq!(
        shifter_refs.hits.len(),
        6,
        "expected all 6 unshadowed Shifter::current_index refs (excluding shadowed inner struct): {:?}",
        shifter_refs.hits
    );
    // Also verify querying from a usage site (`self.current_index +=`) yields the exact same 6 refs.
    let shifter_refs_from_use = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(
                lib_src,
                "self.current_index += self.shift;",
                "current_index",
            ),
            None,
            50,
        )
        .unwrap();
    assert_eq!(shifter_refs_from_use.hits.len(), 6);

    // 2. Sibling local structs sharing field name (`Outer::inner2` vs `Inner2::inner2`):
    //    must NOT cross-contaminate!
    let outer_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "inner2: Option<Inner2>,", "inner2"),
            None,
            50,
        )
        .unwrap();
    assert_eq!(
        outer_refs.hits.len(),
        2,
        "Outer::inner2 must match only the 2 Outer literals, not Inner2: {:?}",
        outer_refs.hits
    );
    let inner2_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "inner2: i32,", "inner2"),
            None,
            50,
        )
        .unwrap();
    assert_eq!(
        inner2_refs.hits.len(),
        1,
        "Inner2::inner2 must match only Inner2 {{ inner2: 2 }}: {:?}",
        inner2_refs.hits
    );

    // 3. Generic-param-dependent opaque `impl Iterator<Item = T>` materialization:
    let opaque_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "first.code_val()", "code_val"),
            None,
        )
        .unwrap();
    assert_eq!(
        opaque_defs.len(),
        1,
        "generic opaque impl Iterator<Item = T> must normalize Item = Payload: {opaque_defs:?}"
    );
    assert_eq!(opaque_defs[0].name, "code_val");

    // 4. Rust 1.0 prelude `DoubleEndedIterator::next_back` and `ExactSizeIterator::len`
    //    must resolve WITHOUT explicit `use std::iter::DoubleEndedIterator;`!
    let nb_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "src[..start].chars().next_back()", "next_back"),
            None,
        )
        .unwrap();
    assert_eq!(
        nb_defs.len(),
        1,
        "prelude DoubleEndedIterator::next_back must resolve on Chars: {nb_defs:?}"
    );
    assert_eq!(nb_defs[0].name, "next_back");
    let rev_len_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let n = it.len();", "len"),
            None,
        )
        .unwrap();
    assert!(
        !rev_len_defs.is_empty() && rev_len_defs.iter().all(|d| d.name == "len"),
        "prelude ExactSizeIterator::len must resolve on core::slice::Iter: {rev_len_defs:?}"
    );

    // 5. UFCS method callables (`.filter_map(Result::ok)`, `.map(Clone::clone)`, `.map_while(Result::ok)`):
    let fm_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, ".filter(|e| e.code_val() > 0)", "code_val"),
            None,
        )
        .unwrap();
    assert_eq!(
        fm_defs.len(),
        1,
        ".filter_map(Result::ok).map(Clone::clone) must substitute Payload (not raw T or Clone): {fm_defs:?}"
    );
    assert_eq!(fm_defs[0].name, "code_val");

    let mw_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "sum += entry.code_val();", "code_val"),
            None,
        )
        .unwrap();
    assert_eq!(
        mw_defs.len(),
        1,
        ".map_while(Result::ok) must substitute Payload into for-loop binding: {mw_defs:?}"
    );
    assert_eq!(mw_defs[0].name, "code_val");

    // 6. `collect::<Box<_>>()` and tuple unzip `collect::<(Vec<_>, Vec<_>)>()` without `_` wildcards:
    let box_hover = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let boxed_nums = nums", "boxed_nums"),
            None,
        )
        .unwrap()
        .expect("boxed_nums hover");
    assert!(
        box_hover.def.signature.contains("Box<[u32]>"),
        "collect::<Box<_>>() must infer Box<[u32]>, got: {}",
        box_hover.def.signature
    );
    let pay_hover = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "(nums, payloads):", "payloads"),
            None,
        )
        .unwrap()
        .expect("payloads hover");
    assert!(
        pay_hover.def.signature.contains("Vec<Payload>"),
        "collect::<(Vec<_>, Vec<_>)>() must infer Vec<Payload>, got: {}",
        pay_hover.def.signature
    );

    // 7. Cross-module `const` dot completion (`sets::EXPR_SET.` when `TokenSet` is NOT imported in lib.rs):
    let const_dot_src =
        lib_src.replace("sets::EXPR_SET.union(sets::ITEM_SET).0", "sets::EXPR_SET.");
    let const_dot_off = const_dot_src.find("sets::EXPR_SET.").unwrap() as u32 + 15;
    let const_dot_comp = engine
        .complete_with_overlay_cancel(
            &lib_path,
            const_dot_off,
            Some(&const_dot_src),
            None,
            64,
            None,
        )
        .unwrap();
    assert!(
        const_dot_comp.items.iter().any(|i| i.label == "union"),
        "cross-module const dot completion must resolve TokenSet in sets.rs and suggest `union`: {:?}",
        const_dot_comp
            .items
            .iter()
            .map(|i| &i.label)
            .collect::<Vec<_>>()
    );

    // 8. Cursor directly on `MyCustomDerive` inside `#[proc_macro_derive(MyCustomDerive)]`:
    let pmd_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(
                lib_src,
                "#[proc_macro_derive(MyCustomDerive)]",
                "MyCustomDerive",
            ),
            None,
        )
        .unwrap();
    assert_eq!(
        pmd_defs.len(),
        1,
        "cursor on #[proc_macro_derive(Name)] must resolve to the derive fn: {pmd_defs:?}"
    );
    assert_eq!(pmd_defs[0].name, "derive_my_custom");

    // 9. Block-local `impl Parser { fn peek(&self) }` called inside `matches!(self.peek(), ...)`
    //    must resolve to the local `Parser::peek`, never hijacked by `other_parser::Parser::peek`!
    let peek_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "matches!(self.peek(), Some(0))", "peek"),
            None,
        )
        .unwrap();
    assert_eq!(
        peek_defs.len(),
        1,
        "local Parser self.peek() in matches! must resolve to local fn peek: {peek_defs:?}"
    );
    assert_eq!(peek_defs[0].name, "peek");
    assert!(
        peek_defs[0].location.byte_start
            > lib_src
                .find("fn test_local_parser_self_method_in_macro")
                .unwrap() as u32,
        "self.peek() must resolve to local Parser::peek, not other_parser::Parser::peek: {peek_defs:?}"
    );

    // 10. Free-function `&mut [T]` deref-to-slice coercion binds `T` for `impl FnMut(&T, &T)` closure params:
    let rank_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "a.rank.cmp(&b.rank)", "rank"),
            None,
        )
        .unwrap();
    assert_eq!(
        rank_defs.len(),
        1,
        "a.rank inside sort_slice_by(&mut vec, |a, b| ...) must resolve to SortEntry::rank: {rank_defs:?}"
    );
    assert_eq!(rank_defs[0].name, "rank");
    let a_hover = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "|a, b| a.rank.cmp", "a"),
            None,
        )
        .unwrap()
        .expect("hover on closure param `a`");
    assert!(
        a_hover.def.signature.contains("SortEntry"),
        "closure param `a` must infer `&SortEntry`, got: {}",
        a_hover.def.signature
    );
}

#[test]
fn round4_review_adversarial_fixes_and_soundness() {
    let tmp = TempWs::new("rsym-round4-review-adversarial");
    let dir = tmp.0.join("ws");
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::write(
        dir.join("Cargo.toml"),
        "[package]\nname = \"r4_adv\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();

    fs::write(
        dir.join("src/mod_a.rs"),
        r#"pub struct Item {
    pub from_a: u32,
}
impl Item {
    pub fn a_val(&self) -> u32 { self.from_a }
}
pub const CONST_A: Item = Item { from_a: 1 };
pub fn make_opaque_a<T>(x: T) -> impl Iterator<Item = (Item, T)> {
    core::iter::once((Item { from_a: 1 }, x))
}
"#,
    )
    .unwrap();

    fs::write(
        dir.join("src/mod_b.rs"),
        r#"pub struct Item {
    pub from_b: u16,
}
impl Item {
    pub fn b_val(&self) -> u16 { self.from_b }
}
pub fn make_opaque_b<T>(x: T) -> impl Iterator<Item = (Item, T)> {
    core::iter::once((Item { from_b: 2 }, x))
}
"#,
    )
    .unwrap();

    let lib_src = r#"pub mod mod_a;
pub mod mod_b;

pub struct Item {
    pub from_root: u8,
}

// 1. Cross-module `const` dot completion must NOT be shadowed by local `struct Item`:
pub fn test_cross_mod_const_dot_no_shadow() {
    let _ = mod_a::CONST_A.from_a;
}

// 2. Opaque `impl Iterator<Item = (Item, T)>` across two modules with same-named `Item`
//    and `&mut impl Iterator<Item = T>` wrapper preservation:
pub fn test_opaque_module_isolation_and_ref_wrapper() -> (u32, u16) {
    let mut it_a = mod_a::make_opaque_a(10u8);
    let mut it_b = mod_b::make_opaque_b(20u8);
    let pair_a = it_a.next().unwrap();
    let pair_b = it_b.next().unwrap();
    (pair_a.0.a_val(), pair_b.0.b_val())
}

// 3. Qualifying-type turbofish (`AliasMap::<K, V>::default()`, `MyBox::<T>::make()`):
pub struct MyMap<K, V, S> {
    pub k: K,
    pub v: V,
    pub s: S,
}
pub struct MyHasher;
pub type AliasMap<K, V> = MyMap<K, V, MyHasher>;
impl<K, V, S> Default for MyMap<K, V, S> {
    fn default() -> Self { loop {} }
}
impl<K, V, S> MyMap<K, V, S> {
    pub fn lookup(&self, _k: &K) -> Option<&V> { None }
}
pub struct Holder {
    pub tag: u32,
}
impl Holder {
    pub fn tag_val(&self) -> u32 { self.tag }
}
pub fn test_qualifying_type_turbofish() -> u32 {
    let cache = core::cell::RefCell::new(AliasMap::<u32, Holder>::default());
    if let Some(h) = cache.borrow().lookup(&0) {
        return h.tag_val();
    }
    0
}

// 4. UFCS method callables: `Clone::clone` on `&&Holder` yields `&Holder`, and
//    `IntoIterator::into_iter` (by-value `self`) on `&Vec<Holder>` yields `&Holder`:
impl Clone for Holder {
    fn clone(&self) -> Self { Holder { tag: self.tag } }
}
pub fn test_ufcs_clone_double_ref(slice: &[&Holder]) -> u32 {
    let mut it = slice.iter().map(Clone::clone);
    let first = it.next().unwrap();
    first.tag_val()
}

// 5. Outer module-level `impl OuterSelf` `self.ping()` must NOT be hijacked by an inner
//    block-local shadowing `struct OuterSelf`:
pub struct OuterSelf;
impl OuterSelf {
    pub fn ping(&self) -> u32 { 1 }
    pub fn run(&self) -> u32 {
        struct OuterSelf;
        impl OuterSelf {
            fn ping(&self) -> u32 { 2 }
            fn inner_call(&self) -> u32 { self.ping() }
        }
        let local = OuterSelf;
        let _ = local.inner_call();
        self.ping()
    }
}

// 6. Function-local struct field Find-Refs: generic `&Local<u32>`, variable shadowing,
//    non-Self associated fn return type, and macro TT chained field (`foo.bar.x`):
macro_rules! sink_tt { ($($t:tt)*) => {}; }
pub fn test_local_field_adversarial() -> u32 {
    struct Local<T> {
        val: T,
    }
    struct Other {
        val: u32,
    }
    impl<T> Local<T> {
        fn new(val: T) -> Self { Local { val } }
        fn into_other() -> Other { Other { val: 7 } }
    }
    fn read_generic(r: &Local<u32>) -> u32 {
        r.val
    }
    let bar = Local::new(10u32);
    let r: &Local<u32> = &bar;
    let mut acc = read_generic(r) + bar.val;
    let other_from_assoc = Local::<u32>::into_other();
    acc += other_from_assoc.val;
    let foo = Other { val: 9 };
    sink_tt!(foo.bar.val);
    let bar = 42u32;
    let _ = bar.val;
    let _cl = |bar| bar.val;
    acc
}

// 7. Raw pointer dot completion (`buf.as_mut_ptr().cast()`):
pub fn test_raw_ptr_dot_completion() {
    let mut buf = vec![0i32; 8];
    let _p = buf.as_mut_ptr().cast::<u8>();
}

// 8. Deref-to-slice coercion soundness (`&mut &Vec<Holder>` and `&mut Arc<[Holder]>` must NOT
//    coerce to `&mut [T]`, while `&mut &mut Vec<Holder>` and `&Arc<[Holder]>` DO):
pub fn take_mut_slice<T, F: FnMut(&T)>(s: &mut [T], mut f: F) {
    if let Some(x) = s.first() { f(x); }
}
pub fn take_shared_slice<T, F: FnMut(&T)>(s: &[T], mut f: F) {
    if let Some(x) = s.first() { f(x); }
}
pub fn test_deref_slice_soundness(
    mut_of_shared: &mut &Vec<Holder>,
    mut_of_mut: &mut &mut Vec<Holder>,
    mut_arc: &mut std::sync::Arc<[Holder]>,
    shared_arc: &std::sync::Arc<[Holder]>,
) {
    take_mut_slice(mut_of_shared, |bad_s| { let _ = bad_s; });
    take_mut_slice(mut_of_mut, |ok_m| { let _ = ok_m.tag_val(); });
    take_mut_slice(mut_arc, |bad_arc| { let _ = bad_arc; });
    take_shared_slice(shared_arc, |ok_arc| { let _ = ok_arc.tag_val(); });
}
"#;
    let lib_path = dir.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world = tmp.0.join("rsym").join("world.ridx");
    fs::create_dir_all(world.parent().unwrap()).unwrap();
    index_workspace(&IndexOptions {
        manifest_path: dir.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("global_shards"),
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // 1. Cross-module `const` dot completion must resolve `mod_a::Item::from_a`, NOT `root::Item::from_root`:
    let dot_src = lib_src.replace("mod_a::CONST_A.from_a", "mod_a::CONST_A.");
    let dot_off = dot_src.find("mod_a::CONST_A.").unwrap() as u32 + "mod_a::CONST_A.".len() as u32;
    let dot_res = engine
        .complete_with_overlay_cancel(&lib_path, dot_off, Some(&dot_src), None, 64, None)
        .unwrap();
    let dot_labels: Vec<&str> = dot_res.items.iter().map(|i| i.label.as_str()).collect();
    assert!(
        dot_labels.contains(&"from_a"),
        "mod_a::CONST_A. must complete `from_a` from mod_a::Item: {dot_labels:?}"
    );
    assert!(
        !dot_labels.contains(&"from_root"),
        "mod_a::CONST_A. must NOT be shadowed by root::Item::from_root: {dot_labels:?}"
    );

    // 2. Opaque module isolation (`mod_a::Item` vs `mod_b::Item` in same fn):
    let a_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "pair_a.0.a_val()", "a_val"),
            None,
        )
        .unwrap();
    assert_eq!(
        a_defs.len(),
        1,
        "pair_a.0.a_val() must resolve to mod_a::Item::a_val: {a_defs:?}"
    );
    assert_eq!(a_defs[0].name, "a_val");
    let b_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "pair_b.0.b_val()", "b_val"),
            None,
        )
        .unwrap();
    assert_eq!(
        b_defs.len(),
        1,
        "pair_b.0.b_val() must resolve to mod_b::Item::b_val: {b_defs:?}"
    );
    assert_eq!(b_defs[0].name, "b_val");

    // 3. Qualifying-type turbofish `AliasMap::<u32, Holder>::default()` inside `RefCell::new(...)`:
    let tag_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "return h.tag_val();", "tag_val"),
            None,
        )
        .unwrap();
    assert_eq!(
        tag_defs.len(),
        1,
        "RefCell::new(AliasMap::<u32, Holder>::default()).borrow().lookup(&0) must resolve Holder::tag_val: {tag_defs:?}"
    );
    assert_eq!(tag_defs[0].name, "tag_val");

    // 4. UFCS `Clone::clone` on `&&Holder` yields `&Holder` (not stripped to `Holder`):
    let clone_hover = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let first = it.next().unwrap();", "first"),
            None,
        )
        .unwrap()
        .expect("hover on `first`");
    assert!(
        clone_hover.def.signature.contains("&Holder"),
        "slice.iter().map(Clone::clone) on &[&Holder] must yield &Holder, got: {}",
        clone_hover.def.signature
    );

    // 5. Outer `impl OuterSelf` `self.ping()` resolves to OUTER ping, while inner `self.ping()` resolves to INNER ping:
    let outer_ping_decl = lib_src.find("pub fn ping(&self) -> u32 { 1 }").unwrap() as u32;
    let inner_ping_decl = lib_src.find("fn ping(&self) -> u32 { 2 }").unwrap() as u32;
    let outer_call_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(
                lib_src,
                "let _ = local.inner_call();\n        self.ping()",
                "self.ping()",
            ) + "self.".len() as u32,
            None,
        )
        .unwrap();
    assert_eq!(
        outer_call_defs.len(),
        1,
        "outer self.ping(): {outer_call_defs:?}"
    );
    assert!(
        outer_call_defs[0].location.byte_start >= outer_ping_decl
            && outer_call_defs[0].location.byte_start < inner_ping_decl,
        "outer self.ping() must resolve to module-level OuterSelf::ping, NOT inner block-local OuterSelf::ping: {outer_call_defs:?}"
    );
    let inner_call_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(
                lib_src,
                "fn inner_call(&self) -> u32 { self.ping() }",
                "ping",
            ),
            None,
        )
        .unwrap();
    assert_eq!(
        inner_call_defs.len(),
        1,
        "inner self.ping(): {inner_call_defs:?}"
    );
    assert!(
        inner_call_defs[0].location.byte_start >= inner_ping_decl,
        "inner self.ping() must resolve to block-local OuterSelf::ping: {inner_call_defs:?}"
    );

    // 6. Function-local struct field Find-Refs adversarial soundness:
    let local_val_decl = byte_of_sub(lib_src, "struct Local<T> {\n        val: T,", "val");
    let local_refs = engine
        .find_refs_at_offset(&lib_path, local_val_decl, None, 50)
        .unwrap();
    let ref_offsets: Vec<u32> = local_refs.hits.iter().map(|h| h.byte_start).collect();
    // MUST include decl, Local { val }, r.val (generic &Local<u32>!), and bar.val (via Local::new):
    assert!(
        ref_offsets.contains(&byte_of_sub(lib_src, "r.val", "val")),
        "generic &Local<u32> param r.val must be found: {ref_offsets:?}"
    );
    assert!(
        ref_offsets.contains(&byte_of_sub(lib_src, "bar.val;", "val")),
        "bar.val (from Local::new -> Self) must be found: {ref_offsets:?}"
    );
    // MUST NOT include Other::val, other_from_assoc.val, sink_tt!(foo.bar.val), shadowed bar.val, or |bar| bar.val!
    for (label, needle) in [
        ("other_from_assoc.val", "other_from_assoc.val"),
        ("sink_tt!(foo.bar.val)", "foo.bar.val"),
        ("shadowed let bar = 42; bar.val", "let _ = bar.val;"),
        ("untyped closure |bar| bar.val", "|bar| bar.val"),
    ] {
        let forbidden_off = byte_of_sub(lib_src, needle, "val");
        assert!(
            !ref_offsets.contains(&forbidden_off),
            "false positive local field ref on `{label}` (offset {forbidden_off}): {ref_offsets:?}"
        );
    }

    // 7. Raw pointer dot completion (`buf.as_mut_ptr().cast()`):
    let ptr_src = lib_src.replace("buf.as_mut_ptr().cast::<u8>()", "buf.as_mut_ptr().");
    let ptr_dot_off =
        ptr_src.find("buf.as_mut_ptr().").unwrap() as u32 + "buf.as_mut_ptr().".len() as u32;
    let ptr_comp = engine
        .complete_with_overlay_cancel(&lib_path, ptr_dot_off, Some(&ptr_src), None, 64, None)
        .unwrap();
    let ptr_labels: Vec<&str> = ptr_comp.items.iter().map(|i| i.label.as_str()).collect();
    assert!(
        ptr_labels.contains(&"cast") && ptr_labels.contains(&"is_null"),
        "buf.as_mut_ptr(). must complete raw pointer methods (`cast`, `is_null`): {ptr_labels:?}"
    );

    // 8. Deref-to-slice coercion soundness:
    let bad_s_hover = engine
        .hover_at_offset(&lib_path, byte_of_sub(lib_src, "|bad_s|", "bad_s"), None)
        .unwrap();
    assert!(
        bad_s_hover
            .as_ref()
            .is_none_or(|h| !h.def.signature.contains("Holder")),
        "&mut &Vec<Holder> must NOT coerce to &mut [T]: {bad_s_hover:?}"
    );
    let bad_arc_hover = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "|bad_arc|", "bad_arc"),
            None,
        )
        .unwrap();
    assert!(
        bad_arc_hover
            .as_ref()
            .is_none_or(|h| !h.def.signature.contains("Holder")),
        "&mut Arc<[Holder]> must NOT coerce to &mut [T]: {bad_arc_hover:?}"
    );
    let ok_m_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "ok_m.tag_val()", "tag_val"),
            None,
        )
        .unwrap();
    assert_eq!(
        ok_m_defs.len(),
        1,
        "&mut &mut Vec<Holder> must coerce to &mut [T]: {ok_m_defs:?}"
    );
    let ok_arc_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "ok_arc.tag_val()", "tag_val"),
            None,
        )
        .unwrap();
    assert_eq!(
        ok_arc_defs.len(),
        1,
        "&Arc<[Holder]> must coerce to &[T]: {ok_arc_defs:?}"
    );
}

#[test]
fn new_exams_macros_code_actions_broken_syntax_and_refs_regressions() {
    let tmp = TempWs::new("new-exams-regressions");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src/sub")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "exam_app"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();

    // Submodule linked ONLY via macro-generated `macro_rules! cfg_client!` (like `hyper/src/cfg.rs`).
    fs::write(
        ws.join("src/sub/client.rs"),
        r#"pub struct ClientTask {
    pub id: u32,
}
impl ClientTask {
    pub fn max_streams(&self) -> usize {
        self.id as usize
    }
}
"#,
    )
    .unwrap();

    fs::write(
        ws.join("src/sub/mod.rs"),
        r#"cfg_client! {
    pub mod client;
    pub use self::client::ClientTask;
}
"#,
    )
    .unwrap();

    let lib_src = r#"macro_rules! cfg_outer {
    ($($item:item)*) => {
        $($item)*
    };
}

cfg_outer! {
    macro_rules! cfg_client {
        ($($item:item)*) => {
            $($item)*
        };
    }
}

pub mod sub;

pub mod fmt_like {
    pub struct Formatter;
    pub type Result = core::result::Result<(), ()>;
    pub trait DisplayLike {
        fn fmt_like(&self, f: &mut Formatter) -> Result;
    }
}

pub mod other_mod {
    pub struct Value;
}

pub trait Convert<T> {
    fn convert(val: T) -> Self;
    fn check(&self, x: other_mod::Value) -> core::result::Result<(), ()>;
}

pub struct MyTarget;

impl fmt_like::DisplayLike for MyTarget {
}

impl Convert<u16> for MyTarget {
}

pub struct SearcherCfg {
    pub a: usize,
    pub b: usize,
    pub c: usize,
}

pub fn make_searcher(a: usize, b: usize) -> SearcherCfg {
    SearcherCfg {
        a: 1 << 10,
        b,
    }
}

pub mod enums {
    pub enum Kind {
        Unit,
        Tuple(u32),
        Struct { x: u32 },
    }
}

pub fn match_struct_variant(k: enums::Kind) {
    match k {
        enums::Kind::Unit => {},
    }
}

pub fn match_glob_variants(k: enums::Kind) {
    use crate::enums::Kind::*;
    match k {
        Unit => {},
        Tuple(_) => {},
    }
}

pub mod util_mod {
    pub fn helper_fn() -> u32 { 1 }
    pub mod deep {
        pub mod arch {
            pub mod helper_fn {}
        }
    }
}

pub fn call_auto_import() {
    let _ = helper_fn();
    let _ = util_mod::helper_fn();
}

pub trait Database {
    type QueryResult: Sized + core::iter::Extend<Self::QueryResult>;
}

pub fn test_nested_fn_macro_and_glob_variant(k: enums::Kind) {
    fn inner_check(x: u32) -> bool { x > 0 }
    assert!(inner_check(1));
    use crate::enums::Kind::*;
    match k {
        Unit => {}
        Tuple(_) => {}
        Struct { .. } => {}
    }
}

pub fn use_macro_client(c: sub::ClientTask) -> usize {
    c.max_streams()
}

pub struct Arc<T>(pub T);
impl<T> Arc<T> {
    pub fn new(v: T) -> Self { Self(v) }
}
pub struct SchedState {
    pub worker_flag: bool,
}
impl SchedState {
    pub fn new() -> Self { Self { worker_flag: true } }
}
pub fn check_arc_field_in_macro() {
    let sched = Arc::new(SchedState::new());
    assert!(sched.worker_flag);
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // 1. Macro-generated `macro_rules! cfg_client!` expanded `sub::client` & `sub::ClientTask`!
    let ct_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "c: sub::ClientTask", "ClientTask"),
            None,
        )
        .unwrap();
    assert_eq!(ct_defs.len(), 1, "ClientTask must resolve: {ct_defs:?}");
    assert_eq!(ct_defs[0].name, "ClientTask");
    let ms_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "c.max_streams()", "max_streams"),
            None,
        )
        .unwrap();
    assert_eq!(ms_defs.len(), 1, "max_streams must resolve: {ms_defs:?}");

    // 2. `implement_missing_members`: qualifies `&mut fmt_like::Formatter` + `fmt_like::Result`,
    //    substitutes `Convert<u16>` (`T -> u16`), and preserves `other_mod::Value` without mangling `::`!
    let disp_off = lib_src
        .find("impl fmt_like::DisplayLike for MyTarget {")
        .unwrap() as u32
        + "impl fmt_like::DisplayLike for MyTarget {".len() as u32;
    let disp_acts = engine.structural_code_actions_at_offset(&lib_path, disp_off, None, None);
    let disp_act = disp_acts
        .iter()
        .find(|a| a.title == "Implement missing members")
        .expect("DisplayLike implement action");
    let disp_edit = &disp_act.edits[0].new_text;
    assert!(
        disp_edit.contains("fmt_like::Formatter") && disp_edit.contains("fmt_like::Result"),
        "must qualify &mut fmt_like::Formatter and shadowed fmt_like::Result, got:\n{disp_edit}"
    );

    let conv_off = lib_src.find("impl Convert<u16> for MyTarget {").unwrap() as u32
        + "impl Convert<u16> for MyTarget {".len() as u32;
    let conv_acts = engine.structural_code_actions_at_offset(&lib_path, conv_off, None, None);
    let conv_act = conv_acts
        .iter()
        .find(|a| a.title == "Implement missing members")
        .expect("Convert<u16> implement action");
    let conv_edit = &conv_act.edits[0].new_text;
    assert!(
        conv_edit.contains("val: u16") && !conv_edit.contains("val: T"),
        "must substitute trait generic T -> u16, got:\n{conv_edit}"
    );
    assert!(
        !conv_edit.contains("other_mod::crate::"),
        "must never insert `crate::` after `::`, got:\n{conv_edit}"
    );

    // 3. `fill_struct_fields`: `1 << 10` must NOT drop `b` as an existing field!
    let sf_off = byte_of_sub(lib_src, "    SearcherCfg {", "{") + 1;
    let sf_acts = engine.structural_code_actions_at_offset(&lib_path, sf_off, None, None);
    let sf_act = sf_acts
        .iter()
        .find(|a| a.title.contains("Fill missing fields"))
        .expect("fill struct fields action");
    let sf_edit = &sf_act.edits[0].new_text;
    assert!(
        sf_edit.contains("c: todo!()") && !sf_edit.contains("b: todo!()"),
        "1 << 10 must not cause duplicate field `b`, got:\n{sf_edit}"
    );

    // 4. `fill_match_arms`: struct variant emits `{ .. }`, glob-imported match emits bare variant!
    let m1_off = lib_src
        .find("match k {\n        enums::Kind::Unit")
        .unwrap() as u32
        + 6;
    let m1_acts = engine.structural_code_actions_at_offset(&lib_path, m1_off, None, None);
    let m1_act = m1_acts
        .iter()
        .find(|a| a.title == "Fill match arms")
        .unwrap_or_else(|| {
            panic!(
                "fill match arms struct variant: acts={m1_acts:?} tdef={:?}",
                engine.goto_type_def_with_overlay(&lib_path, m1_off, None, None)
            )
        });
    assert!(
        m1_act.edits[0]
            .new_text
            .contains("enums::Kind::Struct { .. } => todo!(),"),
        "struct variant must emit `{{ .. }}`, got:\n{}",
        m1_act.edits[0].new_text
    );

    let m2_off = lib_src.find("match k {\n        Unit =>").unwrap() as u32 + 6;
    let m2_acts = engine.structural_code_actions_at_offset(&lib_path, m2_off, None, None);
    let m2_act = m2_acts
        .iter()
        .find(|a| a.title == "Fill match arms")
        .expect("fill match arms glob");
    assert!(
        m2_act.edits[0]
            .new_text
            .contains("Struct { .. } => todo!(),")
            && !m2_act.edits[0].new_text.contains("Kind::Struct"),
        "glob-imported match arms must emit bare variant when Kind isn't in scope, got:\n{}",
        m2_act.edits[0].new_text
    );

    // 5. `auto_import`: call-position `helper_fn()` ranks fn `crate::util_mod::helper_fn`
    //    strictly ahead of deep internal module `crate::util_mod::deep::arch::helper_fn`!
    let ai_off = byte_of_sub(lib_src, "let _ = helper_fn();", "helper_fn");
    let ai_acts = engine.structural_code_actions_at_offset(&lib_path, ai_off, None, None);
    assert!(
        ai_acts
            .first()
            .is_some_and(|a| a.title == "Import `crate::util_mod::helper_fn`"),
        "call-position auto-import must rank fn ahead of deep arch mod: {ai_acts:?}"
    );

    // 6. Find-Refs:
    //    (a) `type QueryResult: Sized + Extend<Self::QueryResult>;` finds self-ref on def line!
    let qr_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "type QueryResult:", "QueryResult"),
            None,
            0,
        )
        .unwrap();
    assert!(
        qr_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("Extend<Self::QueryResult>")),
        "must find self-ref in associated type bounds: {:?}",
        qr_refs.hits
    );
    //    (b) Nested `fn inner_check` called inside `assert!(inner_check(1))`!
    let ic_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "fn inner_check(", "inner_check"),
            None,
            0,
        )
        .unwrap();
    assert!(
        ic_refs.hits.iter().any(|h| h.snippet.contains("assert!")),
        "must find nested fn call inside assert!(): {:?}",
        ic_refs.hits
    );
    //    (c) Bare unit enum variant `Unit => {}` with function-local `use crate::enums::Kind::*;`!
    let unit_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "        Unit,\n", "Unit"),
            None,
            0,
        )
        .unwrap();
    let unit_lines: Vec<u32> = unit_refs.hits.iter().map(|h| h.line).collect();
    assert!(
        unit_refs
            .hits
            .iter()
            .filter(|h| h.snippet.trim().starts_with("Unit =>"))
            .count()
            >= 2,
        "must find bare unit variant refs under function-local glob import: {unit_lines:?}"
    );
    //    (d) `let sched = Arc::new(SchedState::new()); assert!(sched.worker_flag);` must NOT
    //        falsely mismatch bare `Arc` and drop `worker_flag` inside macro token trees!
    let wf_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "pub worker_flag: bool", "worker_flag"),
            None,
            0,
        )
        .unwrap();
    assert!(
        wf_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("assert!(sched.worker_flag)")),
        "must find Arc::new(SchedState::new()) field ref inside macro: {:?}",
        wf_refs.hits
    );

    // 7. Broken syntax & DirtyOverlay:
    //    (a) Unclosed EOF function with trailing space after `, ` still provides signatureHelp!
    let broken_eof = format!(
        "{lib_src}\nstruct LiveProbe {{ f: usize }}\nimpl LiveProbe {{ fn probe_call(&self, a: i32, b: &str) -> usize {{ self.f }} }}\nfn driver(p: &LiveProbe) {{\n    if true {{\n        let _ = p.probe_call(1, "
    );
    let eof_off = broken_eof.len() as u32;
    let ov_eof = engine.parse_overlay_file(&lib_path, Arc::from(broken_eof.as_str()));
    let mut dirty_eof = DirtyOverlay::new();
    if let Some(of) = ov_eof {
        dirty_eof.insert(of);
    }
    let sh = engine
        .signature_help_with_overlay(&lib_path, eof_off, Some(&broken_eof), Some(&dirty_eof))
        .unwrap()
        .expect("unclosed EOF call with trailing space must still return signatureHelp");
    assert!(
        sh.label.contains("probe_call") && sh.active_parameter == 1,
        "unexpected sigHelp: {sh:?}"
    );

    //    (b) Unclosed `{` inside an `impl` method still salvages sibling methods declared below!
    let broken_impl = format!(
        "{lib_src}\nstruct BrokenSvc;\nimpl BrokenSvc {{\n    fn first(&self) {{\n        if true {{\n            self.\n    }}\n    fn second_below(&self) -> usize {{ 42 }}\n}}\n"
    );
    let dot_off = broken_impl.find("self.\n").unwrap() as u32 + "self.".len() as u32;
    let ov_impl = engine.parse_overlay_file(&lib_path, Arc::from(broken_impl.as_str()));
    let mut dirty_impl = DirtyOverlay::new();
    if let Some(of) = ov_impl {
        dirty_impl.insert(of);
    }
    let comp = engine
        .complete_with_overlay_cancel(
            &lib_path,
            dot_off,
            Some(&broken_impl),
            Some(&dirty_impl),
            64,
            None,
        )
        .unwrap();
    let labels: Vec<&str> = comp.items.iter().map(|i| i.label.as_str()).collect();
    assert!(
        labels.contains(&"second_below"),
        "unclosed `{{` inside impl method must still complete sibling method declared below: {labels:?}"
    );
}

#[test]
fn round5_review_adversarial_overlay_actions_refs_blanket_await_regressions() {
    let tmp = TempWs::new("round5-review-adversarial");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"round5_adv\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();

    fs::write(
        ws.join("src/helpers.rs"),
        r#"pub fn helper_fn() -> u32 { 1 }
pub struct Target;
impl Target {
    pub fn make() -> Self { Target }
}
pub enum Kind {
    User(u32),
    Other,
}
pub enum Color {
    Alpha,
    Beta,
}
pub mod other_color {
    pub enum OtherColor {
        Alpha,
    }
}
"#,
    )
    .unwrap();

    fs::write(
        ws.join("src/sub_fs.rs"),
        r#"pub fn remove_file(_p: &str) {}
"#,
    )
    .unwrap();

    fs::write(
        ws.join("src/fut_a.rs"),
        r#"use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll};

pub struct Ready;
impl Future for Ready {
    type Output = u32;
    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        Poll::Ready(1)
    }
}
pub fn make_ready() -> Ready { Ready }
"#,
    )
    .unwrap();

    fs::write(
        ws.join("src/fut_b.rs"),
        r#"use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll};

pub struct Ready;
impl Future for Ready {
    type Output = &'static str;
    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        Poll::Ready("b")
    }
}
"#,
    )
    .unwrap();

    let lib_src = r#"pub mod helpers;
pub mod sub_fs;
pub mod fut_a;
pub mod fut_b;

use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll};

// 1. Glob import postings (`use crate::helpers::*;`)
pub mod consumer {
    use crate::helpers::*;
    pub fn run() -> u32 { helper_fn() }
}

// 2. UTF-8 >256 bytes after `use ` without `;` + `#[allow(...)] use ... as ...;` in fn body
pub fn utf8_and_attr_use_alias() {
    let _msg = "use 🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀";
    #[allow(unused_imports)] use crate::helpers::Target as AttrAlias;
    let _t = AttrAlias::make();
}

// 3. Function-local `use Enum as Alias;` + comment/sibling-block bare pattern scoping
pub fn enum_alias_and_bare_pat_scoping(k: helpers::Kind, x: u32) {
    use crate::helpers::Kind as ErrorKind;
    let _ = match k {
        ErrorKind::User(n) => n,
        ErrorKind::Other => 0,
    };
    // use crate::helpers::Color::*;
    {
        use crate::helpers::Color::*;
        let _ = Alpha;
    }
    let _ = match x {
        Alpha => Alpha,
    };
}

// 4. Supertrait blanket impl (`trait Sub: Super {} impl<T> Sub for T {}`)
pub trait SuperTrait {
    fn super_assoc() -> u32 { 7 }
}
pub trait SubTrait: SuperTrait {}
impl<T> SubTrait for T {}
pub struct PlainType;
pub fn call_super_blanket() -> u32 {
    PlainType::super_assoc()
}

// 5. Concrete `Future` impl arg compatibility (`Wrap<u32>` vs `Wrap<i64>`)
pub struct Wrap<T>(pub T);
pub struct U32Marker;
impl Future for Wrap<u32> {
    type Output = U32Marker;
    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        Poll::Ready(U32Marker)
    }
}
pub async fn check_wrap_await(a: Wrap<u32>, b: Wrap<i64>) {
    let ok_val = a.await;
    let bad_val = b.await;
    let _ = (ok_val, bad_val);
}

// 6. Local tuple struct refs + macro-TT nested fn FP guard
macro_rules! run_it { ($($t:tt)*) => {}; }
pub fn local_tuple_and_macro_nested() {
    struct SendOnDrop(u32);
    impl Drop for SendOnDrop {
        fn drop(&mut self) {}
    }
    let _s = SendOnDrop(42);
    fn debug() {}
    debug();
    run_it!(debug!("should not match fn debug"));
}

// 7. Callable-bounded blanket impl (`LayerFn` for `F: FnOnce`) vs `Box<dyn Erased>`
pub trait Erased {
    fn clone_box(&self) -> Box<dyn Erased>;
}
pub trait LayerFn: FnOnce(u32) -> u32 {
    fn clone_box(&self) -> Box<dyn LayerFn>;
}
impl<F> LayerFn for F
where
    F: FnOnce(u32) -> u32 + Clone + 'static,
{
    fn clone_box(&self) -> Box<dyn LayerFn> {
        Box::new(self.clone())
    }
}
pub struct Holder {
    pub inner: Box<dyn Erased>,
}
impl Holder {
    pub fn dup(&self) -> Box<dyn Erased> {
        self.inner.clone_box()
    }
}

// 8. `.await` origin precedence (`fut_a::make_ready().await` vs imported `fut_b::Ready`)
pub async fn await_origin_test() -> u32 {
    use crate::fut_b::Ready;
    let _: Option<Ready> = None;
    crate::fut_a::make_ready().await
}

// 9. Code actions: defaulted trait generic + method-own `Fn(...) -> Ret` generic + local struct scoping
pub(crate) trait AddLike<Rhs = Self> {
    fn combine(&self, rhs: Rhs) -> Self;
    fn map_fn<F: Fn(u32) -> i32>(&self, f: F) -> F;
}
pub struct Num(pub i32);
impl AddLike for Num {
}

pub fn earlier_local_struct_fn() {
    struct LocalRec {
        wrong_field: u32,
    }
    let _ = LocalRec { wrong_field: 1 };
}
pub fn target_local_struct_fn() {
    let _ = LocalRec {
        a: 1,
    };
    struct LocalRec {
        a: u32,
        b: u32,
    }
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world_path = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_path).unwrap();

    // Check 1: glob import `use crate::helpers::*;` found by Find-Refs on `pub mod helpers`
    let mod_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "pub mod helpers;", "helpers"),
            None,
            0,
        )
        .unwrap();
    assert!(
        mod_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("use crate::helpers::*;")),
        "glob import `use crate::helpers::*;` must be found by Find-Refs: {:?}",
        mod_refs.hits
    );

    // Check 2: UTF-8 >256 bytes + `#[allow(unused_imports)] use ... as AttrAlias;`
    let helpers_path = ws.join("src/helpers.rs");
    let helpers_src = fs::read_to_string(&helpers_path).unwrap();
    let make_refs = engine
        .find_refs_at_offset(
            &helpers_path,
            byte_of_sub(&helpers_src, "pub fn make()", "make"),
            None,
            0,
        )
        .unwrap();
    assert!(
        make_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("AttrAlias::make()")),
        "`#[allow(unused_imports)] use ... as AttrAlias;` must not be skipped (and UTF-8 must not panic): {:?}",
        make_refs.hits
    );

    // Check 3a: function-local `use crate::helpers::Kind as ErrorKind;` -> `ErrorKind::User(n)` found!
    let user_refs = engine
        .find_refs_at_offset(
            &helpers_path,
            byte_of_sub(&helpers_src, "User(u32)", "User"),
            None,
            0,
        )
        .unwrap();
    assert!(
        user_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("ErrorKind::User")),
        "function-local `use Kind as ErrorKind` must find `ErrorKind::User`: {:?}",
        user_refs.hits
    );

    // Check 3b: `// use Color::*;` comment & sibling `{ use Color::*; }` must NOT match outer local pat `Alpha => Alpha`
    let alpha_refs = engine
        .find_refs_at_offset(
            &helpers_path,
            byte_of_sub(&helpers_src, "Alpha,", "Alpha"),
            None,
            0,
        )
        .unwrap();
    assert!(
        !alpha_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("Alpha => Alpha")),
        "sibling-block glob import / comment must NOT match outer local pat binding: {:?}",
        alpha_refs.hits
    );

    // Check 4: supertrait blanket impl `PlainType::super_assoc()` resolves in clean file
    let super_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "PlainType::super_assoc()", "super_assoc"),
            None,
        )
        .unwrap();
    assert!(
        super_defs.iter().any(|d| d.name == "super_assoc"),
        "supertrait blanket impl must resolve `PlainType::super_assoc()`: {super_defs:?}"
    );

    // Check 5: `Wrap<u32>.await` infers `U32Marker`, while `Wrap<i64>.await` does NOT wrongly infer `U32Marker`
    let ok_hov = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let ok_val = a.await;", "ok_val"),
            None,
        )
        .unwrap()
        .expect("hover ok_val");
    assert!(
        ok_hov.def.signature.contains("U32Marker"),
        "Wrap<u32>.await must infer U32Marker: {}",
        ok_hov.def.signature
    );
    let bad_hov = engine
        .hover_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "let bad_val = b.await;", "bad_val"),
            None,
        )
        .unwrap();
    assert!(
        bad_hov
            .as_ref()
            .is_none_or(|h| !h.def.signature.contains("U32Marker")),
        "Wrap<i64>.await must NOT wrongly infer U32Marker: {:?}",
        bad_hov.map(|h| h.def.signature)
    );

    // Check 6a: local tuple struct `SendOnDrop(42)` constructor ref found!
    let sod_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "struct SendOnDrop(u32);", "SendOnDrop"),
            None,
            0,
        )
        .unwrap();
    assert!(
        sod_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("SendOnDrop(42)")),
        "local tuple struct refs must include constructor call `SendOnDrop(42)`: {:?}",
        sod_refs.hits
    );

    // Check 6b: macro invocation `debug!("...")` inside macro TT must NOT match nested `fn debug()`
    let dbg_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "fn debug() {}", "debug"),
            None,
            0,
        )
        .unwrap();
    assert!(
        !dbg_refs.hits.iter().any(|h| h.snippet.contains("debug!(")),
        "macro invocation `debug!(...)` must NOT match nested `fn debug()`: {:?}",
        dbg_refs.hits
    );

    // Check 7: `self.inner.clone_box()` on `Box<dyn Erased>` resolves to `Erased::clone_box`, NOT `LayerFn::clone_box`!
    let cb_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "self.inner.clone_box()", "clone_box"),
            None,
        )
        .unwrap();
    assert!(
        cb_defs.iter().any(|d| d.signature.contains("dyn Erased")),
        "`Box<dyn Erased>::clone_box()` must resolve to `Erased::clone_box`, not `LayerFn::clone_box`: {cb_defs:?}"
    );
    let cb_refs = engine
        .find_refs_at_offset(
            &lib_path,
            byte_of_sub(
                lib_src,
                "fn clone_box(&self) -> Box<dyn Erased>;",
                "clone_box",
            ),
            None,
            0,
        )
        .unwrap();
    assert!(
        cb_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("self.inner.clone_box()")),
        "Find-Refs on `Erased::clone_box` must find `self.inner.clone_box()`: {:?}",
        cb_refs.hits
    );

    // Check 8: `crate::fut_a::make_ready().await` jumps to `fut_a::Ready::poll`, NOT `fut_b::Ready::poll`
    let await_defs = engine
        .goto_def_at_offset(
            &lib_path,
            byte_of_sub(lib_src, "crate::fut_a::make_ready().await", "await"),
            None,
        )
        .unwrap();
    assert!(
        await_defs
            .iter()
            .any(|d| d.location.file.ends_with("fut_a.rs")),
        "`.await` must resolve via Future's defining origin `fut_a.rs`, not caller's `fut_b::Ready`: {await_defs:?}"
    );

    // Check 9a: `implement_missing_members` substitutes defaulted `Rhs = Self` and preserves method-own `F: Fn(u32) -> i32`
    let impl_off = byte_of_sub(lib_src, "impl AddLike for Num {", "{") + 1;
    let impl_acts =
        engine.structural_code_actions_at_offset(&lib_path, impl_off, Some(lib_src), None);
    let impl_act = impl_acts
        .iter()
        .find(|a| a.title == "Implement missing members")
        .expect("must offer Implement missing members");
    let impl_txt = &impl_act.edits[0].new_text;
    assert!(
        impl_txt.contains("rhs: Self") && impl_txt.contains("fn map_fn<F: Fn(u32) -> i32>"),
        "must substitute default `Rhs = Self` and preserve method-own `F: Fn(...) -> ...`: {impl_txt}"
    );

    // Check 9b: `fill_struct_fields` uses lexically enclosing forward-declared `LocalRec { a, b }`, not sibling fn's `wrong_field`
    let rec_off = byte_of_sub(lib_src, "let _ = LocalRec {\n        a: 1,", "{") + 1;
    let rec_acts =
        engine.structural_code_actions_at_offset(&lib_path, rec_off, Some(lib_src), None);
    let rec_act = rec_acts
        .iter()
        .find(|a| a.title.contains("LocalRec"))
        .expect("must offer Fill missing fields of LocalRec");
    let rec_txt = &rec_act.edits[0].new_text;
    assert!(
        rec_txt.contains("b: todo!()") && !rec_txt.contains("wrong_field"),
        "must fill forward-declared enclosing `LocalRec::b`, never sibling fn's `wrong_field`: {rec_txt}"
    );

    // Check 9c: multi-segment `auto_import` `Qualify as` replaces `segments[0]`, NEVER `segments[1]`!
    let qual_src = format!(
        "{lib_src}\npub fn multi_seg_qual() {{\n    let sub_fs = 1;\n    let _ = sub_fs;\n    sub_fs::remove_file(\"x\");\n}}\n"
    );
    let ov_q = engine.parse_overlay_file(&lib_path, Arc::from(qual_src.as_str()));
    let mut dirty_q = DirtyOverlay::new();
    if let Some(of) = ov_q {
        dirty_q.insert(of);
    }
    let seg1_off = byte_of_sub(&qual_src, "sub_fs::remove_file(\"x\")", "remove_file");
    let qual_acts = engine.structural_code_actions_at_offset(
        &lib_path,
        seg1_off,
        Some(&qual_src),
        Some(&dirty_q),
    );
    for act in qual_acts
        .iter()
        .filter(|a| a.title.starts_with("Qualify as `"))
    {
        let e = &act.edits[0];
        let mut patched = qual_src.clone();
        patched.replace_range(e.byte_start as usize..e.byte_end as usize, &e.new_text);
        assert!(
            patched.contains("crate::sub_fs::remove_file(\"x\")")
                && !patched.contains("sub_fs::crate::sub_fs"),
            "multi-segment `Qualify as` must replace `segments[0]`, got: {patched}"
        );
    }

    // Check 10a: `overlay.rs` `stolen_impl_body` recovers BOTH sibling methods AND subsequent top-level `struct`/`impl`!
    let stolen_src = format!(
        "{lib_src}\nstruct Extractor;\nimpl Extractor {{\n    fn broken(&self) {{\n        if true {{\n            let _ = TSeq::\n    }}\n    fn sib_method(&self) -> u32 {{ 1 }}\n}}\nstruct TSeq {{ x: u32 }}\nimpl TSeq {{\n    fn singleton() -> Self {{ TSeq {{ x: 1 }} }}\n}}\n"
    );
    let tseq_off = stolen_src.find("TSeq::\n").unwrap() as u32 + "TSeq::".len() as u32;
    let ov_st = engine
        .parse_overlay_file(&lib_path, Arc::from(stolen_src.as_str()))
        .expect("parse stolen_src overlay");
    assert!(
        ov_st.defs.iter().any(|d| d.name == "sib_method"),
        "stolen_impl_body must salvage sibling method: {:?}",
        ov_st
            .defs
            .iter()
            .map(|d| (&d.name, d.parent_overlay))
            .collect::<Vec<_>>()
    );
    let tseq_def = ov_st
        .defs
        .iter()
        .find(|d| d.name == "TSeq" && d.kind == rsym_store::DefKind::Struct)
        .expect("stolen_impl_body must recover top-level struct TSeq");
    assert_eq!(
        tseq_def.parent_overlay, None,
        "recovered struct TSeq must be top-level, not attached to impl Extractor"
    );
    let mut dirty_st = DirtyOverlay::new();
    dirty_st.insert(ov_st);
    let tseq_comp = engine
        .complete_with_overlay_cancel(
            &lib_path,
            tseq_off,
            Some(&stolen_src),
            Some(&dirty_st),
            64,
            None,
        )
        .unwrap();
    let tseq_labels: Vec<&str> = tseq_comp.items.iter().map(|i| i.label.as_str()).collect();
    assert!(
        tseq_labels.contains(&"singleton"),
        "TSeq:: completion after stolen_impl_body must recover `singleton`: {tseq_labels:?}"
    );

    // Check 10b: nested inline `mod inner { impl Foo { fn broken { if true { ... } } } fn outside_inner() {}`
    let nested_mod_src = format!(
        "{lib_src}\nmod inner_rec {{\n    struct Foo;\n    impl Foo {{\n        fn broken(&self) {{\n            if true {{\n        }}\n        fn sib(&self) {{}}\n    }}\n    fn inside_inner() {{}}\n}}\nfn outside_inner() {{}}\n"
    );
    let ov_nm = engine
        .parse_overlay_file(&lib_path, Arc::from(nested_mod_src.as_str()))
        .expect("parse nested_mod_src overlay");
    let inside_def = ov_nm
        .defs
        .iter()
        .find(|d| d.name == "inside_inner")
        .expect("must recover inside_inner");
    assert_eq!(
        inside_def.inline_mod_path,
        vec!["inner_rec".to_owned()],
        "inside_inner must stay in inline_mod_path [inner_rec]"
    );
    let outside_def = ov_nm
        .defs
        .iter()
        .find(|d| d.name == "outside_inner")
        .expect("must recover outside_inner");
    assert!(
        outside_def.inline_mod_path.is_empty(),
        "outside_inner after closing `}}` of `mod inner_rec` must have empty inline_mod_path, got: {:?}",
        outside_def.inline_mod_path
    );

    // Check 11: item-level gap pre-filter & raw-string-ignoring alias pre-check never miss real
    // item-level `ItemTarget::new()` alongside `static SEQ: AtomicU64 = AtomicU64::new(0)` and
    // raw-string fixtures `r#"type A = B; use c as d; User::new();"#`.
    let item_ws = TempWs::new("r5_item_static_new");
    let item_root = item_ws.0.join("ws");
    fs::create_dir_all(item_root.join("src")).unwrap();
    fs::write(
        item_root.join("Cargo.toml"),
        "[package]\nname = \"r5_item_new\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let item_src = r##"use std::sync::atomic::AtomicU64;
pub struct ItemTarget(pub u32);
impl ItemTarget {
    pub const fn new() -> Self { Self(1) }
}
static SEQ: AtomicU64 = AtomicU64::new(0);
static GLOBAL_ITEM: ItemTarget = ItemTarget::new();
pub fn has_raw_fixture() -> &'static str {
    let _ = Vec::<u32>::new();
    r#"type Fake = ItemTarget; use std::vec::Vec as Fake2; User::new();"#
}
pub fn real_fn_use() -> ItemTarget {
    let _ = SEQ.load(std::sync::atomic::Ordering::Relaxed);
    ItemTarget::new()
}
"##;
    let item_lib = item_root.join("src/lib.rs");
    fs::write(&item_lib, item_src).unwrap();
    let item_world = item_root.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: item_root.join("Cargo.toml"),
        world_path: item_world.clone(),
        shards_dir: item_ws.0.join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let item_eng = NavEngine::open(&item_world).unwrap();
    let item_refs = item_eng
        .find_refs_at_offset(
            &item_lib,
            byte_of_sub(item_src, "pub const fn new()", "new"),
            None,
            0,
        )
        .unwrap();
    assert!(
        item_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("GLOBAL_ITEM")),
        "item-level `static GLOBAL_ITEM = ItemTarget::new()` must be found alongside `AtomicU64::new`: {:?}",
        item_refs.hits
    );
    assert!(
        item_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("ItemTarget::new()") && !h.snippet.contains("GLOBAL_ITEM")),
        "fn-level `ItemTarget::new()` must be found: {:?}",
        item_refs.hits
    );
    assert_eq!(
        item_refs.hits.len(),
        2,
        "must find exact 2 refs (item-level + fn-level) with zero raw-string/AtomicU64 FPs: {:?}",
        item_refs.hits
    );

    // Check 12: item-level gap pre-filter must NOT silently drop bare inherent assoc const args
    // inside unexpanded item-level macros (`gen_handler!(head, HEAD)` -> honest `macro_unexpanded`),
    // AND same-file macro-callback invocations (`all_the_tuples!(impl_mac)`) must flag `macro_unexpanded`.
    let mac_ws = TempWs::new("r5_item_macro_honesty");
    let mac_root = mac_ws.0.join("ws");
    fs::create_dir_all(mac_root.join("src")).unwrap();
    fs::write(
        mac_root.join("Cargo.toml"),
        "[package]\nname = \"r5_mac_honesty\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let mac_src = r#"pub struct Filter(pub u8);
impl Filter {
    pub const HEAD: Self = Self(1);
}
macro_rules! gen_handler {
    ($name:ident, $m:ident) => {
        pub fn $name() -> Filter { Filter::$m }
    };
}
gen_handler!(head_fn, HEAD);

macro_rules! all_tuples {
    ($cb:ident) => { $cb!(A); };
}
macro_rules! impl_cb {
    ($t:ident) => {};
}
all_tuples!(impl_cb);
"#;
    let mac_lib = mac_root.join("src/lib.rs");
    fs::write(&mac_lib, mac_src).unwrap();
    let mac_world = mac_root.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: mac_root.join("Cargo.toml"),
        world_path: mac_world.clone(),
        shards_dir: mac_ws.0.join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let mac_eng = NavEngine::open(&mac_world).unwrap();
    let head_refs = mac_eng
        .find_refs_at_offset(
            &mac_lib,
            byte_of_sub(mac_src, "pub const HEAD:", "HEAD"),
            None,
            0,
        )
        .unwrap();
    assert!(
        head_refs.incomplete.iter().any(|r| r == "macro_unexpanded"),
        "bare `HEAD` inside item-level macro `gen_handler!(head_fn, HEAD)` must honestly report macro_unexpanded: {head_refs:?}"
    );
    let cb_mac_refs = mac_eng
        .find_refs_at_offset(
            &mac_lib,
            byte_of_sub(mac_src, "macro_rules! impl_cb", "impl_cb"),
            None,
            0,
        )
        .unwrap();
    assert!(
        cb_mac_refs
            .incomplete
            .iter()
            .any(|r| r == "macro_unexpanded"),
        "same-file macro callback `all_tuples!(impl_cb)` must honestly report macro_unexpanded: {cb_mac_refs:?}"
    );
}

#[test]
fn round6_appstack_refs_ufcs_pin_query_actions_and_rename_regressions() {
    let tmp = TempWs::new("round6-appstack");
    let root = tmp.0.join("ws");
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = \"r6_app\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();

    let lib_src = r#"
pub mod error {
    pub struct Kind;
}

pub mod trace {
    macro_rules! log_err {
        ($msg:expr) => { let _ = $msg; };
    }
    pub(crate) use log_err;
}

pub mod sub {
    pub fn query_as(_sql: &str) -> u32 { 1 }
}

#[macro_export]
macro_rules! query_as {
    ($s:expr) => { $s };
}
pub use crate::sub::query_as;

pub mod test_helpers {
    pub mod inner {
        pub const VAL: u32 = 7;
    }
    pub use self::inner::*;
}

macro_rules! cfg_server {
    ($($it:item)*) => { $($it)* };
}

pub trait Dispatch {
    type PollBody;
    fn should_poll(&self) -> bool;
}

pub struct Server;
pub trait Marker {}

cfg_server! {
    impl Marker for Server {}

    impl Dispatch for Server {
        type PollBody = u8;
        fn should_poll(&self) -> bool {
            let _: Self::PollBody = 1u8;
            true
        }
    }
}

pub trait Database {
    type Arguments;
}
pub struct Postgres;
pub struct MySql;
pub struct PgArgs;
impl Database for Postgres {
    type Arguments = PgArgs;
}

pub struct Query<DB: Database, A>(DB, A);
pub struct Map<DB: Database, F, A>(DB, F, A);
pub struct AnyConn;

pub fn make_query<DB: Database>(_sql: &str) -> Query<DB, <DB as Database>::Arguments> {
    loop {}
}

impl<DB: Database> Query<DB, <DB as Database>::Arguments> {
    pub fn bind(self, _v: i32) -> Self { self }
    pub fn try_map<F>(self, _f: F) -> Map<DB, F, <DB as Database>::Arguments> { loop {} }
}

impl<DB: Database, F, A> Map<DB, F, A> {
    pub fn fetch_one(self, _conn: &mut AnyConn) -> i32 { 42 }
}

pub trait Type<DB> {
    fn type_info() -> u32;
}
impl Type<Postgres> for [u8] {
    fn type_info() -> u32 { 1 }
}
impl Type<Postgres> for str {
    fn type_info() -> u32 { 2 }
}

pub trait Decode<DB>: Sized {
    fn decode(_v: u8) -> Result<Self, ()>;
}
impl Decode<Postgres> for &'static str {
    fn decode(_v: u8) -> Result<Self, ()> { Ok("") }
}
impl Decode<Postgres> for Vec<u8> {
    fn decode(_v: u8) -> Result<Self, ()> { Ok(Vec::new()) }
}
impl Decode<MySql> for &[u8] {
    fn decode(_v: u8) -> Result<Self, ()> { Ok(&[]) }
}

pub trait IntoResponse {
    fn into_response(self) -> u32;
}
impl IntoResponse for () {
    fn into_response(self) -> u32 { 0 }
}

pub struct AnyArgBuf(#[doc(hidden)] pub Vec<u8>);

pub trait LayerFn: FnOnce(u32) -> u64 {}

#[pin_project(project = CaseProj)]
pub struct Wrapper<T> {
    #[pin]
    pub inner: T,
    pub tag: u32,
}

pub struct MacroUsed;
macro_rules! use_macro_sym {
    () => {
        impl $crate::MacroUsed {}
    };
}

pub enum MyErr {
    Glob { glob: Option<String>, err: u32 },
    Io(u32),
}

pub fn exercise(conn: &mut AnyConn, buf: AnyArgBuf, f: Box<dyn LayerFn>, e: MyErr) -> Result<i32, ()> {
    use crate::error::Kind;
    let _k = Kind;
    // Sentence ending in a period.
    crate::trace::log_err!("boom");

    let q_res = make_query("SELECT 1")
        .bind(1)
        .try_map(|x: i32| x)
        .fetch_one(conn);
    let _t1 = <[u8] as Type<Postgres>>::type_info();
    let _t2 = <str as Type<Postgres>>::type_info();
    let _s: &'static str = Decode::<Postgres>::decode(0)?;
    let _v: Vec<u8> = Decode::decode(0)?;
    let _m = <&[u8] as Decode<MySql>>::decode(0)?;
    let _r = ().into_response();
    let _b = buf.0;
    let _out = (f)(1u32);
    fn local_handler() -> u32 { 9 }
    let _h = local_handler;
    let _ = match e {
        MyErr::Glob { glob: Some(ref g), ref err } => { let _ = (g, err); 1 }
        MyErr::Io(_) => 2,
    };
    Ok(q_res)
}
"#;
    let lib_rs = root.join("src/lib.rs");
    fs::write(&lib_rs, lib_src).unwrap();
    let world = root.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: root.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let eng = NavEngine::open(&world).unwrap();

    // 1. Trailing-period comment before macro call must NOT reject macro ref; `use crate::error::Kind` must not FP.
    let log_refs = eng
        .find_refs_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "macro_rules! log_err", "log_err"),
            None,
            0,
        )
        .unwrap();
    assert!(
        log_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("log_err!(\"boom\")")),
        "comment ending in `.` before `log_err!` must still find ref: {log_refs:?}"
    );

    // 2. `use self::inner::*;` inside inline `mod test_helpers` must find ref to `mod test_helpers`.
    let mod_refs = eng
        .find_refs_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "pub mod test_helpers", "test_helpers"),
            None,
            0,
        )
        .unwrap();
    assert!(
        mod_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("self::inner")),
        "`use self::inner::*;` must count as ref to `mod test_helpers`: {mod_refs:?}"
    );

    // 3. Macro-wrapped `cfg_server! { impl Dispatch for Server { type PollBody; fn should_poll; } }` overrides + Self::PollBody.
    let pb_refs = eng
        .find_refs_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "type PollBody;", "PollBody"),
            None,
            0,
        )
        .unwrap();
    assert!(
        pb_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("type PollBody = u8")),
        "cfg_server!-wrapped `type PollBody = u8` override must be found: {pb_refs:?}"
    );
    assert!(
        pb_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("Self::PollBody")),
        "cfg_server!-wrapped `Self::PollBody` must be found: {pb_refs:?}"
    );
    let sp_refs = eng
        .find_refs_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "fn should_poll(&self)", "should_poll"),
            None,
            0,
        )
        .unwrap();
    assert!(
        sp_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("fn should_poll(&self) -> bool {")),
        "cfg_server!-wrapped `fn should_poll` override must be found: {sp_refs:?}"
    );

    // 4. UFCS Go-to-Def on `<[u8] as Type<Postgres>>::type_info`, `<str as Type<Postgres>>::type_info`,
    //    and `let _s: &'static str = Decode::<Postgres>::decode(0)?;`.
    let def_u8 = eng
        .goto_def_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "<[u8] as Type<Postgres>>::type_info", "type_info"),
            None,
        )
        .unwrap();
    assert_eq!(def_u8.len(), 1);
    assert!(
        def_u8[0].signature.contains("type_info") && def_u8[0].location.line > 75,
        "<[u8] as Type<Postgres>>::type_info must jump to concrete impl: {def_u8:?}"
    );
    let def_str_dec = eng
        .goto_def_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "Decode::<Postgres>::decode(0)", "decode"),
            None,
        )
        .unwrap();
    assert_eq!(def_str_dec.len(), 1);
    assert!(
        def_str_dec[0].location.line > 85,
        "let _s: &'static str = Decode::<Postgres>::decode(0)? must jump to concrete `&'static str` impl: {def_str_dec:?}"
    );

    // 5. Find-Refs on `impl Decode<Postgres> for Vec<u8>::decode` must find `let _v: Vec<u8> = Decode::decode(0)?;`
    //    and reject `<&[u8] as Decode<MySql>>::decode(0)?`!
    let vec_dec_refs = eng
        .find_refs_at_offset(
            &lib_rs,
            byte_of_sub(
                lib_src,
                "impl Decode<Postgres> for Vec<u8> {\n    fn decode",
                "decode",
            ),
            None,
            0,
        )
        .unwrap();
    assert!(
        vec_dec_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("let _v: Vec<u8>")),
        "must find `let _v: Vec<u8> = Decode::decode(0)?;`: {vec_dec_refs:?}"
    );
    assert!(
        !vec_dec_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("<&[u8] as Decode<MySql>>")),
        "must reject `<&[u8] as Decode<MySql>>::decode` FP: {vec_dec_refs:?}"
    );

    // 6. Chained `Query<DB, <DB as Database>::Arguments>` `.bind().try_map().fetch_one()` + `AnyArgBuf.0` + `Box<dyn LayerFn>` + local fn item!
    let q_hover = eng
        .hover_at_offset(&lib_rs, byte_of_sub(lib_src, "let q_res =", "q_res"), None)
        .unwrap()
        .expect("q_res hover");
    assert_eq!(q_hover.instantiated_type.as_deref(), Some("i32"));
    let buf_hover = eng
        .hover_at_offset(&lib_rs, byte_of_sub(lib_src, "let _b = buf.0;", "_b"), None)
        .unwrap()
        .expect("_b hover");
    assert_eq!(buf_hover.instantiated_type.as_deref(), Some("Vec<u8>"));
    let out_hover = eng
        .hover_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "let _out = (f)(1u32);", "_out"),
            None,
        )
        .unwrap()
        .expect("_out hover");
    assert_eq!(out_hover.instantiated_type.as_deref(), Some("u64"));
    let h_hover = eng
        .hover_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "let _h = local_handler;", "_h"),
            None,
        )
        .unwrap()
        .expect("_h hover");
    assert!(
        h_hover
            .instantiated_type
            .as_deref()
            .is_some_and(|t| t.contains("fn() -> u32")),
        "local fn value must infer fn ptr: {h_hover:?}"
    );

    // 7. `().into_response()` dot completion & `crate::query_as` path completion (macro + fn both offered!).
    let unit_off = byte_of_sub(lib_src, "let _r = ().into_response();", "into_response");
    let unit_comp = eng
        .complete_with_overlay_cancel(&lib_rs, unit_off, None, None, 64, None)
        .unwrap();
    assert!(
        unit_comp.items.iter().any(|c| c.label == "into_response"),
        "`().` completion must include `into_response`: {:?}",
        unit_comp.items.iter().map(|c| &c.label).collect::<Vec<_>>()
    );
    let path_src = format!("{lib_src}\nfn _p() {{ let _ = crate::query_as; }}\n");
    let p_off = byte_of_sub(&path_src, "crate::query_as;", "query_as");
    let p_comp = eng
        .complete_with_overlay_cancel(&lib_rs, p_off, Some(&path_src), None, 128, None)
        .unwrap();
    let p_labels: Vec<&str> = p_comp.items.iter().map(|c| c.label.as_str()).collect();
    assert!(
        p_labels.contains(&"query_as") && p_labels.iter().any(|l| l.starts_with("query_as!")),
        "path completion must offer BOTH `query_as` fn AND `query_as!` macro: {p_labels:?}"
    );

    // 8. Pure-static `#[pin_project(project = CaseProj)]` synthesis creates `CaseProj` + `project()`.
    let proj_syms = eng.search_symbols("CaseProj", true, 10);
    assert!(
        proj_syms.iter().any(|s| s.name == "CaseProj"),
        "pure-static #[pin_project(project = CaseProj)] must index CaseProj: {proj_syms:?}"
    );

    // 9. `fill_match_arms` detects refutable sub-pattern `MyErr::Glob { glob: Some(ref g), .. }` as uncovered!
    let match_off = byte_of_sub(lib_src, "let _ = match e {", "match");
    let actions = eng.structural_code_actions_at_offset(&lib_rs, match_off, None, None);
    assert!(
        actions.iter().any(|a| a.title == "Fill match arms"),
        "refutable sub-pattern arm must still offer Fill match arms: {actions:?}"
    );

    // 10. Fail-closed rename refuses renaming `MacroUsed` referenced via `$crate::MacroUsed` in `macro_rules!`.
    let rn_out = eng
        .workspace_rename_checked_with_overlay(
            &lib_rs,
            byte_of_sub(lib_src, "pub struct MacroUsed;", "MacroUsed"),
            "MacroRenamed",
            None,
            None,
            None,
        )
        .unwrap();
    assert!(
        matches!(rn_out, rsym_resolve::WorkspaceRenameOutcome::Refused(_)),
        "renaming symbol referenced in macro_rules! template must refuse fail-closed: {rn_out:?}"
    );
}

#[test]
fn round6_review_fixes_regressions() {
    let ws = TempWs::new("r6_review_fixes");
    let root = ws.0.join("ws");
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = \"r6rev\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_src = r#"
use std::pin::pin;

pub struct BoxErr;
pub trait HttpBody { type Error; }
pub trait BodyExt: HttpBody {
    fn map_frame(self) -> Self where Self: Sized { self }
}
impl<T: ?Sized> BodyExt for T where T: HttpBody {}

pub trait Svc<Req> {
    type Future;
    fn call(&mut self, req: Req) -> Self::Future;
}
pub struct Req<B>(pub B);
pub struct Route<E = ()>(pub E);
pub struct RouteFut;
impl<B, E> Svc<Req<B>> for Route<E>
where
    B: HttpBody,
    B::Error: Into<BoxErr>,
{
    type Future = RouteFut;
    fn call(&mut self, _req: Req<B>) -> RouteFut { RouteFut }
}
impl<S: Svc<R> + ?Sized, R> Svc<R> for Box<S> {
    type Future = S::Future;
    fn call(&mut self, req: R) -> S::Future { (**self).call(req) }
}

pub trait Database { type Arguments; type QueryResult; }
pub struct AnyDb;
pub struct AnyArgs;
pub struct AnyRes;
impl Database for AnyDb {
    type Arguments = AnyArgs;
    type QueryResult = AnyRes;
}
pub trait IntoArguments<DB> {}
pub trait Executor { type Database; }
pub struct AnyConn;
impl Executor for &mut AnyConn { type Database = AnyDb; }
pub struct Query<DB, A>(std::marker::PhantomData<(DB, A)>);
pub fn query<DB: Database>() -> Query<DB, <DB as Database>::Arguments> {
    Query(std::marker::PhantomData)
}
impl<DB, A> Query<DB, A>
where
    DB: Database,
    A: IntoArguments<DB>,
{
    pub fn execute<E>(self, _exec: E) -> Result<DB::QueryResult, ()>
    where
        E: Executor<Database = DB>,
    {
        Err(())
    }
}

pub trait Connected { type ConnectInfo; }
pub struct TlsStream<T>(pub T);
impl<T: Connected> Connected for TlsStream<T> {
    type ConnectInfo = T::ConnectInfo;
}
pub type UnboundedIoInfo<IO> = <TlsStream<IO> as Connected>::ConnectInfo;

pub enum Target {
    Field { receiver_expr: u32 },
}

pub enum Error { Boom }
macro_rules! std_err_mac {
    () => {
        let _: Option<&dyn std::error::Error> = None;
    };
}

pub trait VariantAcc { type Error; }
pub trait EnumAcc {
    type Error: serde::de::Error;
    type Variant: VariantAcc<Error = Self::Error>;
    type DispErr: core::fmt::Display;
}
pub struct MyEnumAcc;
impl EnumAcc for MyEnumAcc {}

pub struct StreamObj;
impl StreamObj {
    pub fn next_item(&mut self) -> u32 { 1 }
}

/// Doc comment before derive and pin_project
#[derive(Debug)]
#[pin_project(project = ExactLineProj)]
pub struct PinnedWithDoc {
    pub x: u32,
}

pub fn probe_all<B: HttpBody>(
    mut route: Route,
    req: Req<B>,
    mut boxed: Box<dyn Svc<Req<B>, Future = RouteFut>>,
    conn: &mut AnyConn,
    t: Option<Target>,
    body: B,
) {
    let _rf = route.call(req);
    let _bf = boxed.call(Req(body));
    let _qr = query().execute(conn);
    let mut s = pin!(StreamObj);
    let _n = s.next_item();
    let _d = dbg!(StreamObj);
    assert!(matches!(t, Some(Target::Field { ref receiver_expr }) if *receiver_expr == 1));
    let _ = Error::Boom;
    std_err_mac!();
}
"#;
    let lib_rs = root.join("src/lib.rs");
    fs::write(&lib_rs, lib_src).unwrap();

    let world_path = ws.0.join("world.ridx");
    let shards_dir = ws.0.join("shards");
    let opts = IndexOptions {
        manifest_path: root.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir,
        include_std: true,
        allow_proc_macros: false,
        threads: 2,
        cargo_cfg: Default::default(),
    };
    index_workspace(&opts).unwrap();
    let eng = NavEngine::open(&world_path).unwrap();

    // 1. `route.call(req)` resolves despite `where B::Error: Into<BoxErr>` on unbound `B`.
    let route_call_defs = eng
        .goto_def_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "route.call(req)", "call"),
            None,
        )
        .unwrap();
    assert!(
        route_call_defs
            .iter()
            .any(|d| d.signature.contains("fn call(&mut self, _req: Req<B>)")),
        "Route::call must resolve through `B::Error` unbound where pred: {route_call_defs:?}"
    );

    // 2. `boxed.call(...)` on `Box<dyn Svc<...>>` resolves to `impl Svc for Box<S>`, NOT trait `Svc`.
    let boxed_call_defs = eng
        .goto_def_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "boxed.call(Req(body))", "call"),
            None,
        )
        .unwrap();
    assert!(
        boxed_call_defs
            .iter()
            .any(|d| d.signature.contains("fn call(&mut self, req: R)")),
        "Box<dyn Svc>::call must resolve to `impl Svc for Box<S>`: {boxed_call_defs:?}"
    );

    // 3. `query().execute(conn)` resolves through `A = DB::Arguments` + `E: Executor<Database = DB>`.
    let q_hover = eng
        .hover_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "let _qr = query()", "_qr"),
            None,
        )
        .unwrap()
        .expect("_qr hover");
    assert!(
        q_hover
            .instantiated_type
            .as_deref()
            .is_some_and(|t| t.contains("AnyRes")),
        "query().execute(conn) must resolve DB=AnyDb -> AnyRes: {q_hover:?}"
    );

    // 4. `std::pin::pin!(StreamObj)` infers `Pin<&mut StreamObj>` (not `()`) & `dbg!(StreamObj)` infers `StreamObj`.
    let n_hover = eng
        .hover_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "let _n = s.next_item()", "_n"),
            None,
        )
        .unwrap()
        .expect("_n hover");
    assert_eq!(
        n_hover.instantiated_type.as_deref(),
        Some("u32"),
        "pin!(StreamObj) must infer Pin<&mut StreamObj> so .next_item() -> u32: {n_hover:?}"
    );
    let d_hover = eng
        .hover_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "let _d = dbg!(StreamObj)", "_d"),
            None,
        )
        .unwrap()
        .expect("_d hover");
    assert_eq!(
        d_hover.instantiated_type.as_deref(),
        Some("StreamObj"),
        "dbg!(StreamObj) must infer StreamObj: {d_hover:?}"
    );

    // 5. Dot completion on generic param `body: B where B: HttpBody` offers blanket `BodyExt::map_frame`.
    let comp_src = lib_src.replace(
        "let _bf = boxed.call(Req(body));",
        "let _bf = body.map_f\n    let _bf2 = boxed.call(Req(body));",
    );
    let comp_off = byte_of_sub(&comp_src, "body.map_f", "map_f") + 5;
    let ov_c = eng.parse_overlay_file(&lib_rs, Arc::from(comp_src.as_str()));
    let mut dirty_c = DirtyOverlay::new();
    if let Some(of) = ov_c {
        dirty_c.insert(of);
    }
    let body_comp = eng
        .complete_with_overlay_cancel(&lib_rs, comp_off, Some(&comp_src), Some(&dirty_c), 64, None)
        .unwrap();
    assert!(
        body_comp.items.iter().any(|c| c.label == "map_frame"),
        "dot completion on generic `B: HttpBody` must include blanket `BodyExt::map_frame`: {:?}",
        body_comp.items.iter().map(|c| &c.label).collect::<Vec<_>>()
    );

    // 6. `assert!(matches!(t, Some(Target::Field { ref receiver_expr })))` resolves `receiver_expr` to field!
    let match_field_defs = eng
        .goto_def_at_offset(
            &lib_rs,
            byte_of_sub(
                lib_src,
                "Some(Target::Field { ref receiver_expr })",
                "receiver_expr",
            ),
            None,
        )
        .unwrap();
    assert!(
        match_field_defs
            .iter()
            .any(|d| d.kind == "field" && d.name == "receiver_expr"),
        "matches! pattern shorthand `ref receiver_expr` must resolve to field def: {match_field_defs:?}"
    );

    // 7. Renaming workspace `enum Error` is NOT falsely refused due to `std::error::Error` in `macro_rules!`.
    let rn_err = eng
        .workspace_rename_checked_with_overlay(
            &lib_rs,
            byte_of_sub(lib_src, "pub enum Error", "Error"),
            "AppError",
            None,
            None,
            None,
        )
        .unwrap();
    assert!(
        matches!(rn_err, rsym_resolve::WorkspaceRenameOutcome::Edits(_)),
        "std::error::Error in macro_rules! must NOT falsely refuse renaming workspace Error: {rn_err:?}"
    );

    // 8. `default_assoc_type_placeholder` ignores `<Error = Self::Error>` and `serde::de::Error`,
    //    using `core::convert::Infallible` only for top-level `Display`/`Error` bounds.
    let impl_off = byte_of_sub(lib_src, "impl EnumAcc for MyEnumAcc {}", "{") + 1;
    let acts = eng.structural_code_actions_at_offset(&lib_rs, impl_off, None, None);
    let act = acts
        .iter()
        .find(|a| a.title == "Implement missing members")
        .expect("must offer Implement missing members");
    let txt = &act.edits[0].new_text;
    assert!(
        txt.contains("type Variant = ();")
            && txt.contains("type Error = ();")
            && txt.contains("type DispErr = core::convert::Infallible;"),
        "assoc type placeholders must distinguish top-level Display from `<Error = ...>` / `serde::de::Error`: {txt}"
    );

    // 9. `<TlsStream<IO> as Connected>::ConnectInfo` with unbounded `IO` resolves to trait decl, not bounded impl.
    let conn_defs = eng
        .goto_def_at_offset(
            &lib_rs,
            byte_of_sub(
                lib_src,
                "<TlsStream<IO> as Connected>::ConnectInfo",
                "ConnectInfo",
            ),
            None,
        )
        .unwrap();
    let trait_line = lib_src[..lib_src.find("pub trait Connected").unwrap()]
        .lines()
        .count()
        + 1;
    assert!(
        conn_defs
            .iter()
            .any(|d| d.location.line as usize == trait_line),
        "unbounded generic `<TlsStream<IO> as Connected>::ConnectInfo` must resolve to trait decl (line {trait_line}): {conn_defs:?}"
    );

    // 10. `#[pin_project(project = ExactLineProj)]` preceded by doc comment & `#[derive(Debug)]`
    //     anchors `ExactLineProj` on the exact `#[pin_project]` attribute line (not doc/`#[derive]`)
    //     and keeps `PinnedWithDoc` unique (preserving `--proc-macros` base-item deduplication).
    let pp_attr_line = lib_src[..lib_src
        .find("#[pin_project(project = ExactLineProj)]")
        .unwrap()]
        .lines()
        .count()
        + 1;
    let pp_syms = eng.search_symbols("ExactLineProj", true, 10);
    assert!(
        pp_syms
            .iter()
            .any(|s| s.name == "ExactLineProj" && s.location.line as usize == pp_attr_line),
        "ExactLineProj must anchor on exact #[pin_project] line {pp_attr_line}: {pp_syms:?}"
    );
    let base_syms: Vec<_> = eng
        .search_symbols("PinnedWithDoc", true, 10)
        .into_iter()
        .filter(|s| s.name == "PinnedWithDoc")
        .collect();
    assert_eq!(
        base_syms.len(),
        1,
        "PinnedWithDoc must not be duplicated: {base_syms:?}"
    );
}

#[test]
fn final_mile_general_nav_refs_macros_and_assoc_actions() {
    let tmp = TempWs::new("final_mile_general");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"final_mile\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();

    let lib_src = r#"
pub struct Report { pub count: usize }

pub fn diverging_match_arm(flag: bool) -> Result<usize, &'static str> {
    let report = match flag {
        true => {
            return Err("early");
        }
        false => Report { count: 7 },
    };
    Ok(report.count)
}

pub mod err_alias {
    pub trait BaseErr {
        fn msg(&self) -> &'static str;
    }
    pub struct MyErr;
    impl BaseErr for MyErr {
        fn msg(&self) -> &'static str { "ok" }
    }
    pub use crate::err_alias::BaseErr as StdErr;
    pub trait CtxExt<T, E> {
        fn with_ctx(self) -> T;
    }
    impl<T, E: StdErr> CtxExt<T, E> for Result<T, E> {
        fn with_ctx(self) -> T { loop {} }
    }
    pub fn call_ctx(r: Result<u32, MyErr>) -> u32 {
        r.with_ctx()
    }
}

pub mod assoc_bounds {
    pub trait Buf {
        fn remaining(&self) -> usize;
    }
    pub trait Body {
        type Data: Buf;
    }
    pub struct Conn<I, B, T> {
        pub io: I,
        pub _b: core::marker::PhantomData<(B, T)>,
    }
    impl<I, B: Buf, T> Conn<I, B, T> {
        pub fn new(io: I) -> Conn<I, B, T> {
            Conn { io, _b: core::marker::PhantomData }
        }
        pub fn can_read_body(&self) -> bool { true }
    }
    pub struct Dispatch<I, Bs: Body, T> {
        pub conn: Conn<I, Bs::Data, T>,
    }
    impl<I, Bs: Body, T> Dispatch<I, Bs, T> {
        pub fn poll_read(&self) -> bool {
            self.conn.can_read_body()
        }
    }
    pub trait Transport {}
    // Capture-avoiding substitution: callee `Conn::<I, B, T>::new(io)` must NOT bind
    // its uninstantiated `B` and `T` to caller's unrelated `B` and `T`!
    pub fn handshake<T: Transport, B>(io: T) -> bool {
        let conn = Conn::new(io);
        conn.can_read_body()
    }
}

pub mod layer_proj {
    pub trait Service<R> {
        type Future;
        fn call(&mut self, req: R) -> Self::Future;
    }
    pub trait CloneService<R>: Service<R> {}
    pub struct BoxClone<T>(pub Box<dyn CloneService<T>>);
    impl<S: Service<R> + ?Sized, R> Service<R> for Box<S> {
        type Future = S::Future;
        fn call(&mut self, req: R) -> Self::Future { self.as_mut().call(req) }
    }
    impl<T> BoxClone<T> {
        pub fn call_inner(&mut self, req: T) {
            let _ = self.0.call(req);
        }
    }

    pub trait Layer<S> {
        type Service;
    }
    pub struct Spawn<T>(pub T);
    impl<T> Spawn<T> {
        pub fn call<R>(&mut self, req: R) -> T::Future where T: Service<R> {
            self.0.call(req)
        }
    }
    pub struct LimitLayer;
    pub struct LimitSvc<S>(pub S);
    pub struct LimitFut;
    impl LimitFut {
        pub fn finish(self) -> usize { 1 }
    }
    impl<S> Layer<S> for LimitLayer {
        type Service = LimitSvc<S>;
    }
    impl<S, R> Service<R> for LimitSvc<S> {
        type Future = LimitFut;
        fn call(&mut self, _req: R) -> Self::Future { LimitFut }
    }
    pub fn spawn_layer<L: Layer<u8>>(_l: L) -> Spawn<L::Service> { loop {} }
    pub fn test_layer() -> usize {
        let mut svc = spawn_layer(LimitLayer);
        let fut = svc.call(1u8);
        fut.finish()
    }
}

pub mod macro_items {
    macro_rules! opaque_future {
        (pub type $name:ident = $ty:ty;) => {
            pub struct $name($ty);
        };
    }
    opaque_future! {
        pub type MyOpaqueFuture = u32;
    }
    bitflags::bitflags! {
        pub struct MyFlags: u32 {
            const ALPHA = 1;
            const BETA = 2;
        }
    }
    pin_project! {
        #[project = KindProj]
        pub enum Kind<A, B> {
            Left { #[pin] inner: A },
            Right { #[pin] inner: B },
        }
    }
    pub fn use_macro_items() -> (MyOpaqueFuture, MyFlags, Kind<u8, u16>) {
        let _p: Option<KindProj<'_, u8, u16>> = None;
        let k = Kind::Right { inner: 2u16 };
        (MyOpaqueFuture(0), MyFlags::BETA, k)
    }
}

pub mod expr_macro_rec {
    pub struct Responder;
    impl Responder {
        pub fn send_ok(&self) -> bool { true }
    }
    pub struct Handle;
    impl Handle {
        pub fn next(&self) -> Option<(u32, Responder)> { None }
    }
    macro_rules! assert_req {
        ($h:expr, $exp:expr) => {
            assert_req!($h, $exp,)
        };
        ($h:expr, $exp:expr, $($arg:tt)*) => {{
            let (_actual, resp) = match $h.next() {
                Some(v) => v,
                None => panic!(),
            };
            resp
        }};
    }
    pub fn run(h: Handle) -> bool {
        assert_req!(h, 42).send_ok()
    }
}

pub mod macro_refs {
    pub struct Dir;
    impl Dir {
        pub fn create_bytes(&self, _name: &str) {}
    }
    macro_rules! rgtest {
        ($name:ident, $f:expr) => {
            #[allow(dead_code)]
            fn $name() { let _ = $f; }
        };
    }
    rgtest!(t1, |dir: Dir| {
        dir.create_bytes("a");
    });

    pub trait Column {
        fn col_name(&self) -> &str;
    }
    pub trait Database {
        type Column: Column;
    }
    pub trait DatabaseExt: Database {}
    pub struct Describe<DB: Database>(pub Vec<DB::Column>);
    impl<DB: Database> Describe<DB> {
        pub fn columns(&self) -> &[DB::Column] { &self.0 }
    }
    pub fn check_col<DB: DatabaseExt>(d: &Describe<DB>) {
        let c = &d.columns()[0];
        let _ = format!("{}", c.col_name());
    }

    pub struct LinesCodec;
    impl LinesCodec {
        pub fn new_with_max_length(_n: usize) -> Self { Self }
    }
    pub trait Decoder {
        fn decode(&mut self) -> bool;
    }
    impl Decoder for LinesCodec {
        fn decode(&mut self) -> bool { true }
    }
    pub fn check_codec() {
        let mut codec = LinesCodec::new_with_max_length(8);
        assert!(codec.decode());
    }

    pub fn check_fn_body_task_local() {
        tokio::task_local! {
            static REQ_ID: u32;
        }
        let _ = REQ_ID;
        assert_eq!(REQ_ID, REQ_ID);
    }
}

pub mod domain_assoc_action {
    pub trait DomainErr {}
    pub trait DomainVar {}
    pub trait DomainAccess {
        type Error: DomainErr;
        type Variant: DomainVar;
        fn next_var(self) -> Result<Self::Variant, Self::Error>;
    }
    pub struct MyDomainErr;
    pub struct MyUnitVar;
    impl DomainVar for MyUnitVar {}
    pub trait OtherAccess {
        type Error: DomainErr;
    }
    impl OtherAccess for MyUnitVar {
        type Error = MyDomainErr;
    }
    pub struct MyAccess;
    impl DomainAccess for MyAccess {
    }
}

pub fn nested_sig_help_case(mut replacement: impl FnMut(&str, &mut String)) {
    fn never_equal(dent: u32, handle: &str) -> bool { dent == handle.len() as u32 }
    let _ = never_equal(1, "x");
    let mut out = String::new();
    replacement("hi", &mut out);
}

pub mod unit_struct_kw {
    #[allow(non_camel_case_types)]
    pub struct state;
}

pub fn local_shadow_of_unit_struct(state: u32) -> u32 {
    let f = |state: u32| state + 1;
    f(state)
}

pub mod cfg_item_macro_case {
    pub mod types {
        pub struct BigDecimal;
    }
    macro_rules! test_type { ($($t:tt)*) => {}; }
    #[cfg(feature = "never_enabled_feat")]
    test_type!(crate::cfg_item_macro_case::types::BigDecimal);
    test_type!(crate::cfg_item_macro_case::types::BigDecimal);
}
"#;
    let lib_rs = ws.join("src/lib.rs");
    fs::write(&lib_rs, lib_src).unwrap();

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: true,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let eng = NavEngine::open(&world).unwrap();

    // 1. Diverging match arm preserves tail type of subsequent arm (`report.count`).
    let d1 = eng
        .goto_def_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "Ok(report.count)", "count"),
            None,
        )
        .unwrap();
    assert!(
        d1.iter().any(|d| d.name == "count"),
        "diverging match arm: {d1:?}"
    );

    // 2. Import-aliased trait bound (`use BaseErr as StdErr; impl<E: StdErr> CtxExt`) resolves `r.with_ctx()`.
    let d2 = eng
        .goto_def_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "r.with_ctx()", "with_ctx"),
            None,
        )
        .unwrap();
    assert!(
        d2.iter().any(|d| d.name == "with_ctx"),
        "aliased trait bound: {d2:?}"
    );

    // 3. Assoc-type trait bound (`type Data: Buf;`) + capture-avoiding `Conn::new(io)` inside `handshake<T, B>`.
    let d3a = eng
        .goto_def_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "self.conn.can_read_body()", "can_read_body"),
            None,
        )
        .unwrap();
    assert!(
        d3a.iter().any(|d| d.name == "can_read_body"),
        "Bs::Data: Buf bound: {d3a:?}"
    );
    let d3b = eng
        .goto_def_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "conn.can_read_body()", "can_read_body"),
            None,
        )
        .unwrap();
    assert!(
        d3b.iter().any(|d| d.name == "can_read_body"),
        "capture-avoiding Conn::new: {d3b:?}"
    );

    // 4. `Box<dyn CloneService<T>>` supertrait `Service<T>` AND `spawn_layer(LimitLayer)` -> `LimitFut::finish`.
    let d4a = eng
        .goto_def_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "self.0.call(req)", "call"),
            None,
        )
        .unwrap();
    assert!(
        d4a.iter().any(|d| d.name == "call"),
        "dyn supertrait Box<S>: {d4a:?}"
    );
    let d4b = eng
        .goto_def_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "fut.finish()", "finish"),
            None,
        )
        .unwrap();
    assert!(
        d4b.iter().any(|d| d.name == "finish"),
        "spawn_layer concrete L::Service: {d4b:?}"
    );

    // 5. Macro-wrapped exact name spans (`opaque_future!`, `bitflags!` const, `pin_project!` proj & variant field).
    let line_of = |needle: &str| {
        lib_src[..lib_src.find(needle).unwrap()]
            .bytes()
            .filter(|&b| b == b'\n')
            .count() as u32
            + 1
    };
    let d5_op = eng
        .goto_def_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "(MyOpaqueFuture(0)", "MyOpaqueFuture"),
            None,
        )
        .unwrap();
    assert_eq!(
        d5_op[0].location.line,
        line_of("pub type MyOpaqueFuture"),
        "opaque_future line: {d5_op:?}"
    );
    let d5_bf = eng
        .goto_def_at_offset(&lib_rs, byte_of_sub(lib_src, "MyFlags::BETA", "BETA"), None)
        .unwrap();
    assert_eq!(
        d5_bf[0].location.line,
        line_of("const BETA = 2"),
        "bitflags const line: {d5_bf:?}"
    );
    let d5_proj = eng
        .goto_def_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "Option<KindProj<", "KindProj"),
            None,
        )
        .unwrap();
    assert_eq!(
        d5_proj[0].location.line,
        line_of("#[project = KindProj]"),
        "pin_project proj line: {d5_proj:?}"
    );
    let d5_var = eng
        .goto_def_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "Kind::Right { inner: 2u16 }", "inner"),
            None,
        )
        .unwrap();
    assert_eq!(
        d5_var[0].location.line,
        line_of("Right { #[pin] inner: B }"),
        "pin_project Right::inner line: {d5_var:?}"
    );

    // 6. Recursive workspace expression `macro_rules!` (`assert_req!(h, 42).send_ok()`).
    let d6 = eng
        .goto_def_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "assert_req!(h, 42).send_ok()", "send_ok"),
            None,
        )
        .unwrap();
    assert!(
        d6.iter().any(|d| d.name == "send_ok"),
        "recursive expr macro: {d6:?}"
    );

    // 7. Find-Refs inside macros: `rgtest!` closure param, `DB::Column` supertrait, `new_with_max_length`, fn-body `task_local!`.
    let r_dir = eng
        .find_refs_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "pub fn create_bytes", "create_bytes"),
            None,
            0,
        )
        .unwrap();
    assert_eq!(
        r_dir.hits.len(),
        1,
        "rgtest! typed closure param ref: {:?}",
        r_dir.hits
    );
    let r_col = eng
        .find_refs_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "fn col_name(&self)", "col_name"),
            None,
            0,
        )
        .unwrap();
    assert_eq!(
        r_col.hits.len(),
        1,
        "DB::Column supertrait ref in format!: {:?}",
        r_col.hits
    );
    let r_dec = eng
        .find_refs_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "fn decode(&mut self) -> bool;", "decode"),
            None,
            0,
        )
        .unwrap();
    assert!(
        r_dec
            .hits
            .iter()
            .any(|h| h.snippet.contains("assert!(codec.decode())")),
        "new_with_max_length ref: {:?}",
        r_dec.hits
    );
    let r_tl = eng
        .find_refs_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "static REQ_ID: u32;", "REQ_ID"),
            None,
            0,
        )
        .unwrap();
    assert!(
        r_tl.target.is_some() && r_tl.hits.len() == 3,
        "fn-body task_local! refs: {r_tl:?}"
    );

    // 8. `implement_missing_members` resolves domain assoc bounds (`MyDomainErr`, `MyUnitVar`).
    let impl_off = lib_src.find("impl DomainAccess for MyAccess {").unwrap() as u32
        + "impl DomainAccess for MyAccess {".len() as u32;
    let acts = eng.structural_code_actions_at_offset(&lib_rs, impl_off, None, None);
    let act = acts
        .iter()
        .find(|a| a.title == "Implement missing members")
        .expect("DomainAccess action");
    let txt = &act.edits[0].new_text;
    assert!(
        txt.contains("type Error = MyDomainErr;") && txt.contains("type Variant = MyUnitVar;"),
        "domain assoc bounds must pick unique same-file impl/sibling types, got:\n{txt}"
    );

    // 9. Nested local `fn` & `impl FnMut(...)` param signature help.
    let sh = eng
        .signature_help_with_overlay(
            &lib_rs,
            byte_of_sub(lib_src, "never_equal(1, \"x\")", "\"x\""),
            None,
            None,
        )
        .unwrap()
        .expect("nested fn signature help");
    assert!(
        sh.label.contains("never_equal") && sh.active_parameter == 1,
        "got: {sh:?}"
    );
    let sh_cb = eng
        .signature_help_with_overlay(
            &lib_rs,
            byte_of_sub(lib_src, "replacement(\"hi\", &mut out)", "&mut out"),
            None,
            None,
        )
        .unwrap()
        .expect("impl FnMut param signature help");
    assert!(
        sh_cb.label.contains("FnMut(&str, &mut String)") && sh_cb.active_parameter == 1,
        "got: {sh_cb:?}"
    );

    // 10. Lowercase unit struct `pub struct state;` must NOT match local vars named `state`.
    let r_state = eng
        .find_refs_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "pub struct state;", "state"),
            None,
            0,
        )
        .unwrap();
    assert!(
        r_state.hits.is_empty(),
        "local var `state` must not match unit struct `state`: {:?}",
        r_state.hits
    );

    // 11. Inactive `#[cfg(feature = "never_enabled_feat")]` item-level macro call is skipped,
    //     while the active `test_type!(...::types::...)` call is preserved!
    let r_types = eng
        .find_refs_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "pub mod types {", "types"),
            None,
            0,
        )
        .unwrap();
    assert_eq!(
        r_types.hits.len(),
        1,
        "only active item-level macro call must count: {:?}",
        r_types.hits
    );
}

#[test]
fn adversarial_review_fixes_overlay_mod_fast_dot_cfg_comments_and_unbounded_assoc() {
    let tmp = TempWs::new("adv-review-fixes");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "adv_fix"
version = "0.1.0"
edition = "2021"
"#,
    )
    .unwrap();
    let sub_src = r#"pub trait HiddenFlag {
    fn flag_name(&self) -> &'static str;
}
pub struct SubItem {
    pub val: u32,
}
impl SubItem {
    pub fn sub_val(&self) -> u32 { self.val }
}
pub fn get_flag() -> &'static dyn HiddenFlag { todo!() }
"#;
    let lib_src = r##"mod sub;
use sub::SubItem;

pub struct Target {
    pub id: u32,
}
impl Target {
    pub fn hit(&self, a: u32, b: u32) -> u32 { self.id + a + b }
    pub fn make_from_raw(x: u32) -> Self { Self { id: x } }
}

pub struct Wrapper(pub Target);
impl core::ops::Deref for Wrapper {
    type Target = Target;
    fn deref(&self) -> &Target { &self.0 }
}

pub struct Factory;
impl Factory {
    pub fn new_widget() -> Widget { Widget }
    pub fn hit(&self) -> u32 { 0 }
}
pub struct Widget;
impl Widget {
    pub fn hit(&self) -> u32 { 1 }
}

pub struct Holder {
    pub inner: Target,
}
impl Holder {
    pub fn call_self_and_inner(&self, t: &Target, w: &Wrapper) -> u32 {
        // impl Target comment must NOT disable fast-check or drop real hits
        let a = t.hit(1, 2);
        let b = self.inner.hit(3, 4);
        let c = w.hit(5, 6);
        a + b + c
    }
}

pub fn inner_block_shadowing_must_not_drop_outer_ref(t: &Target, cond: bool) -> u32 {
    if cond {
        let t: Vec<u8> = Vec::new();
        let _ = t.len();
    }
    t.hit(1, 2)
}

pub fn ctor_fast_path_soundness() {
    let w = Factory::new_widget();
    assert_eq!(w.hit(), 1);
}

// #[cfg(feature = "disabled")]
macro_rules! keep_mod_ref { ($p:path) => {}; }
#[doc = "#[cfg(feature = \"disabled\")]"]
keep_mod_ref!(crate::sub::SubItem);

pub fn local_alias_and_sig_help(t: &Target) {
    type Tgt = Target;
    let _ = Tgt::make_from_raw(7);
    assert_eq!(t.hit(1, 2), 3);
}

pub fn unimported_dyn_dot_probe() {
    let f = sub::get_flag();
    let _ = f.flag_name();
}

pub trait InternerLike {
    type Const;
}
pub struct MyInterner;
impl InternerLike for MyInterner {
    type Const = u32;
}
pub trait FolderLike<I: InternerLike> {
    fn fold_const(&mut self, c: I::Const) -> I::Const;
}
pub struct MyFolder;
impl FolderLike<MyInterner> for MyFolder {
}

pub struct NoErr;
pub trait UnifyLike {
    type Error;
    fn unify(&self) -> Result<(), Self::Error>;
}
pub struct KeyA;
impl UnifyLike for KeyA {
    type Error = NoErr;
    fn unify(&self) -> Result<(), Self::Error> { Ok(()) }
}
pub struct KeyB;
impl UnifyLike for KeyB {
}

pub struct MyVec<T>(core::marker::PhantomData<T>);
impl<T> MyVec<T> {
    pub fn with_capacity(_n: usize) -> Self { Self(core::marker::PhantomData) }
}
pub trait ByteExt {
    fn put_u64_le(&mut self, v: u64);
}
impl ByteExt for MyVec<u8> {
    fn put_u64_le(&mut self, _v: u64) {}
}
pub fn unbound_vec_trait_test() {
    let mut buf = MyVec::with_capacity(64);
    buf.put_u64_le(42);
}
pub fn rigid_generic_vec_must_not_resolve<T>(mut buf: MyVec<T>) {
    buf.put_u64_le(42);
}

pub fn prim_path_probe() {
    let _ = i32::cmp;
    let _ = f64::abs;
}
"##;
    let lib_rs = ws.join("src/lib.rs");
    let sub_rs = ws.join("src/sub.rs");
    fs::write(&lib_rs, lib_src).unwrap();
    fs::write(&sub_rs, sub_src).unwrap();

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: true,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let eng = NavEngine::open(&world).unwrap();

    // 1. DirtyOverlay out-of-line `mod sub;` bridging (`use sub::SubItem;` resolves while `lib.rs` is dirty!).
    let dirty_lib = format!("{lib_src}\npub fn dirty_fn(x: SubItem) -> u32 {{ x.sub_val() }}\n");
    let mut ov = DirtyOverlay::new();
    let of = eng
        .parse_overlay_file(&lib_rs, Arc::from(dirty_lib.as_str()))
        .expect("parse overlay");
    ov.insert(of);
    let d_sub = eng
        .goto_def_with_overlay(
            &lib_rs,
            byte_of_sub(&dirty_lib, "x: SubItem", "SubItem"),
            Some(&dirty_lib),
            Some(&ov),
        )
        .unwrap();
    assert_eq!(
        d_sub.len(),
        1,
        "DirtyOverlay out-of-line mod sub::SubItem: {d_sub:?}"
    );
    assert!(d_sub[0].location.file.ends_with("sub.rs"));

    // 2. FastDotCheck adversarial soundness: Deref wrapper + inner-block shadowing + self/inner/param.
    let r_hit = eng
        .find_refs_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "pub fn hit(&self, a: u32", "hit"),
            None,
            0,
        )
        .unwrap();
    assert!(
        r_hit
            .hits
            .iter()
            .any(|h| h.snippet.contains("t.hit(1, 2)") && h.line > 40),
        "inner-block shadowed `let t: Vec<u8>` must NOT drop outer `t.hit(1, 2)`: {:?}",
        r_hit.hits
    );
    assert!(
        r_hit.hits.iter().any(|h| h.snippet.contains("w.hit(5, 6)")),
        "custom Deref wrapper `w.hit(5, 6)` must NOT be dropped: {:?}",
        r_hit.hits
    );
    assert!(
        r_hit
            .hits
            .iter()
            .any(|h| h.snippet.contains("self.inner.hit(3, 4)")),
        "self.inner.hit(3, 4) must be matched: {:?}",
        r_hit.hits
    );

    // 3. Constructor fast-path: `Factory::new_widget() -> Widget` must attribute `w.hit()` to `Widget::hit`,
    //    NOT `Factory::hit`!
    let r_fhit = eng
        .find_refs_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "pub fn hit(&self) -> u32 { 0 }", "hit"),
            None,
            0,
        )
        .unwrap();
    assert!(
        !r_fhit.hits.iter().any(|h| h.snippet.contains("w.hit()")),
        "Factory::new_widget() must NOT mis-type `w` as Factory: {:?}",
        r_fhit.hits
    );
    let r_whit = eng
        .find_refs_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "pub fn hit(&self) -> u32 { 1 }", "hit"),
            None,
            0,
        )
        .unwrap();
    assert!(
        r_whit.hits.iter().any(|h| h.snippet.contains("w.hit()")),
        "Widget::hit must find `w.hit()` via Factory::new_widget(): {:?}",
        r_whit.hits
    );

    // 4. `// #[cfg(feature = "disabled")]` comment and `#[doc = "#[cfg(...)]"]` must NOT hide
    //    active item-level macro refs!
    let r_sub = eng
        .find_refs_at_offset(
            &sub_rs,
            byte_of_sub(sub_src, "pub struct SubItem", "SubItem"),
            None,
            0,
        )
        .unwrap();
    assert!(
        r_sub
            .hits
            .iter()
            .any(|h| h.snippet.contains("keep_mod_ref!")),
        "comment/doc containing #[cfg(feature = ...)] must NOT drop active macro ref: {:?}",
        r_sub.hits
    );

    // 5. Function-local `type Tgt = Target; Tgt::make_from_raw(7)` resolves to `Target::make_from_raw`.
    let d_alias = eng
        .goto_def_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "Tgt::make_from_raw(7)", "make_from_raw"),
            None,
        )
        .unwrap();
    assert_eq!(d_alias.len(), 1, "local alias assoc fn: {d_alias:?}");
    assert_eq!(d_alias[0].name, "make_from_raw");

    // 6. SignatureHelp on whitespace after comma inside `assert_eq!(t.hit(1, |2), 3)` AND unclosed `(`.
    let ws_off = lib_src.find("t.hit(1, 2)").unwrap() as u32 + "t.hit(1, ".len() as u32;
    let sh_ws = eng
        .signature_help_with_overlay(&lib_rs, ws_off, None, None)
        .unwrap()
        .expect("sigHelp on whitespace after comma inside assert_eq!");
    assert!(
        sh_ws.label.contains("hit") && sh_ws.active_parameter == 1,
        "got: {sh_ws:?}"
    );
    let unclosed_src = lib_src.replace("assert_eq!(t.hit(1, 2), 3);", "assert_eq!(t.hit(1, ");
    let unc_off = unclosed_src.find("assert_eq!(t.hit(1, ").unwrap() as u32
        + "assert_eq!(t.hit(1, ".len() as u32;
    let sh_unc = eng
        .signature_help_with_overlay(&lib_rs, unc_off, Some(&unclosed_src), None)
        .unwrap()
        .expect("sigHelp inside unclosed assert_eq!");
    assert!(
        sh_unc.label.contains("hit") && sh_unc.active_parameter == 1,
        "got: {sh_unc:?}"
    );

    // 7. Unimported `&dyn HiddenFlag` dot completion honors `ty.origin`.
    let dyn_dot_src = lib_src.replace("let _ = f.flag_name();", "let _ = f.;");
    let dyn_off = dyn_dot_src.find("let _ = f.;").unwrap() as u32 + "let _ = f.".len() as u32;
    let dyn_comp = eng
        .complete_with_overlay_cancel(&lib_rs, dyn_off, Some(&dyn_dot_src), None, 64, None)
        .unwrap();
    assert!(
        dyn_comp.items.iter().any(|i| i.label == "flag_name"),
        "unimported &dyn HiddenFlag must complete flag_name: {:?}",
        dyn_comp.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    // 8. `implement_missing_members`: E0223 `<MyInterner as InternerLike>::Const` + unanimous
    //    sibling impl `type Error = NoErr;` for unbounded associated type.
    let f_off = lib_src
        .find("impl FolderLike<MyInterner> for MyFolder {")
        .unwrap() as u32
        + "impl FolderLike<MyInterner> for MyFolder {".len() as u32;
    let f_acts = eng.structural_code_actions_at_offset(&lib_rs, f_off, None, None);
    let f_txt = &f_acts
        .iter()
        .find(|a| a.title == "Implement missing members")
        .expect("FolderLike action")
        .edits[0]
        .new_text;
    assert!(
        f_txt.contains("<MyInterner as InternerLike>::Const"),
        "E0223 disambiguation expected, got:\n{f_txt}"
    );
    let u_off = lib_src.find("impl UnifyLike for KeyB {").unwrap() as u32
        + "impl UnifyLike for KeyB {".len() as u32;
    let u_acts = eng.structural_code_actions_at_offset(&lib_rs, u_off, None, None);
    let u_txt = &u_acts
        .iter()
        .find(|a| a.title == "Implement missing members")
        .expect("UnifyLike action")
        .edits[0]
        .new_text;
    assert!(
        u_txt.contains("type Error = NoErr;"),
        "unanimous same-file sibling impl must populate unbounded assoc type, got:\n{u_txt}"
    );

    // 9. Unbound ADT arg trait proving: `MyVec::with_capacity(64).put_u64_le(42)` resolves,
    //    while rigid generic `fn<T>(buf: MyVec<T>) { buf.put_u64_le(42); }` does NOT!
    let d_ok = eng
        .goto_def_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "buf.put_u64_le(42);", "put_u64_le"),
            None,
        )
        .unwrap();
    assert_eq!(
        d_ok.len(),
        1,
        "unbound MyVec<T> must resolve unique ByteExt impl: {d_ok:?}"
    );
    assert_eq!(d_ok[0].name, "put_u64_le");
    let impl_override_line = lib_src[..lib_src.find("fn put_u64_le(&mut self, _v: u64)").unwrap()]
        .bytes()
        .filter(|&b| b == b'\n')
        .count() as u32
        + 1;
    assert_eq!(
        d_ok[0].location.line, impl_override_line,
        "must jump directly to concrete `impl ByteExt for MyVec<u8>::put_u64_le`: {d_ok:?}"
    );
    let rigid_pos = lib_src.rfind("buf.put_u64_le(42);").unwrap() as u32 + 4;
    let d_rigid = eng.goto_def_at_offset(&lib_rs, rigid_pos, None).unwrap();
    assert!(
        d_rigid.is_empty(),
        "rigid generic MyVec<T> must NOT falsely resolve ByteExt for MyVec<u8>: {d_rigid:?}"
    );

    // 10. Primitive `i32::` path completion includes `cmp`/`clone`, while `f64::` excludes `Ord::cmp`.
    let i32_src = lib_src.replace("let _ = i32::cmp;", "let _ = i32::;");
    let i32_off = i32_src.find("let _ = i32::;").unwrap() as u32 + "let _ = i32::".len() as u32;
    let i32_comp = eng
        .complete_with_overlay_cancel(&lib_rs, i32_off, Some(&i32_src), None, 128, None)
        .unwrap();
    let i32_labels: Vec<&str> = i32_comp.items.iter().map(|i| i.label.as_str()).collect();
    assert!(
        i32_labels.contains(&"cmp") && i32_labels.contains(&"clone"),
        "i32:: must include prelude Ord/Clone methods: {i32_labels:?}"
    );
    let f64_src = lib_src.replace("let _ = f64::abs;", "let _ = f64::;");
    let f64_off = f64_src.find("let _ = f64::;").unwrap() as u32 + "let _ = f64::".len() as u32;
    let f64_comp = eng
        .complete_with_overlay_cancel(&lib_rs, f64_off, Some(&f64_src), None, 128, None)
        .unwrap();
    assert!(
        !f64_comp.items.iter().any(|i| i.label == "cmp"),
        "f64:: must NOT claim Ord::cmp"
    );
}

#[test]
fn p0_p1_holistic_opt_safety_ranking_propagation_and_cancellation() {
    use std::sync::atomic::AtomicBool;

    let tmp = TempWs::new("holistic-opt-sub2");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "holistic_opt"
version = "0.1.0"
edition = "2021"
"#,
    )
    .unwrap();

    let mod_a_src = r#"pub struct State {
    pub x: u32,
}
impl State {
    pub fn run(&self) -> u32 {
        self.x
    }
}
"#;
    let mod_b_src = r#"pub struct State {
    pub x: u32,
}
impl State {
    pub fn run(&self) -> u32 {
        self.x
    }
}
"#;
    let lib_src = r#"pub mod a;
pub mod b;

use std::marker::PhantomData;

pub fn use_both_states(sa: &a::State, sb: &b::State) -> u32 {
    sa.x + sb.x + sa.run() + sb.run()
}

pub fn generic_unresolved_field<T>(t: T) {
    let _ = t.x;
}

pub enum WrapTarget {
    RecordField {
        struct_path: u32,
        is_global: bool,
        field_name: String,
    },
}

pub fn nested_record_pat_test(opt: Option<WrapTarget>) -> usize {
    match opt {
        Some(WrapTarget::RecordField {
            struct_path,
            is_global,
        }) => {
            let _ = (struct_path, is_global);
            1
        }
        None => 0,
    }
}

pub trait UnifyValLike {
    fn merge(&self) -> u32;
}
pub struct TypeVarVal<'a>(&'a str);
impl<'a> UnifyValLike for TypeVarVal<'a> {
    fn merge(&self) -> u32 { 1 }
}
pub struct ConstVarVal<'a>(&'a str);
impl<'a> UnifyValLike for ConstVarVal<'a> {
    fn merge(&self) -> u32 { 2 }
}
pub trait UnifyKeyLike {
    type Value: UnifyValLike;
    fn tag() -> &'static str;
}
pub struct TyKey<'a> {
    pub id: u32,
    _marker: PhantomData<TypeVarVal<'a>>,
}
impl<'a> UnifyKeyLike for TyKey<'a> {
}
pub struct AmbigKey;
impl UnifyKeyLike for AmbigKey {
}

fn maybe_home() -> Option<std::path::PathBuf> {
    None
}
pub fn expand_tilde_like(path: &str) -> String {
    let home = match maybe_home() {
        None => return path.to_string(),
    };
    path.replace("~", &home)
}

#[derive(Clone)]
pub struct CfgOptionsLike {
    pub raw: u32,
}
impl CfgOptionsLike {
    pub fn eval_str(&self, _expr: &str) -> bool { true }
    pub fn with_crate_features(&self) -> Self { Self { raw: self.raw } }
    pub fn eval_partial(&self) -> u32 { self.raw }
}
pub fn populate_clone_into_popularity(c: &CfgOptionsLike) {
    let _1 = c.clone();
    let _2 = c.clone();
    let _3 = c.clone();
    let _4: CfgOptionsLike = c.clone().into();
    let _5: CfgOptionsLike = c.clone().into();
}
pub fn dot_rank_cfg_probe(base: &CfgOptionsLike) {
    let _ = base.eval_str("a");
}

pub struct Metrics;
impl Metrics {
    pub fn alpha_count(&self) -> usize { 0 }
    pub fn label_name(&self) -> String { String::new() }
}
pub fn take_label(_id: usize, _label: String) {}
pub struct Holder<T>(pub T);
impl<T> Holder<T> {
    pub fn set_val(&mut self, _v: T) {}
}
pub fn call_arg_rank_probe(m: &Metrics, mut h: Holder<String>, aaa_count: usize, zzz_label: String) {
    take_label(1, m.alpha_count());
    take_label(1, zzz_label.clone());
    h.set_val(zzz_label);
    let _ = aaa_count;
}

pub struct ErrKind;
pub struct RawItem;
impl From<&RawItem> for String {
    fn from(_: &RawItem) -> String { String::new() }
}
pub fn iter_collect_backprop_probe(xs: &[RawItem], strs: &[&str]) {
    let names: Vec<String> = xs.iter().map(|x| x.into()).collect();
    let nums = strs.iter().map(|s| s.parse().unwrap()).collect::<Vec<u32>>();
    let res: Result<Vec<String>, ErrKind> = xs.iter().map(|x| Ok(x.into())).collect();
    let filtered: Vec<String> = xs.iter().filter_map(|x| Some(x.into())).collect();
    let flattened: Vec<String> = xs.iter().flat_map(|x| [x.into()]).collect();
    let _ = (names, nums, res, filtered, flattened);
}

impl CfgOptionsLike {
    pub fn make_copy(&self) -> Self {
        Self { raw: self.raw }
    }
}
"#;

    let a_rs = ws.join("src/a.rs");
    let b_rs = ws.join("src/b.rs");
    let lib_rs = ws.join("src/lib.rs");
    fs::write(&a_rs, mod_a_src).unwrap();
    fs::write(&b_rs, mod_b_src).unwrap();
    fs::write(&lib_rs, lib_src).unwrap();

    let world = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: true,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let eng = NavEngine::open(&world).unwrap();

    // 1. Two dirty modules `a::State` vs `b::State`: ref & rename isolation + unresolved `T.x` fail-closed.
    let mut dirty_ab = DirtyOverlay::new();
    let dirty_a = format!("{mod_a_src}// dirty a\n");
    let dirty_b = format!("{mod_b_src}// dirty b\n");
    dirty_ab.insert(
        eng.parse_overlay_file(&a_rs, Arc::from(dirty_a.as_str()))
            .expect("parse dirty a.rs"),
    );
    dirty_ab.insert(
        eng.parse_overlay_file(&b_rs, Arc::from(dirty_b.as_str()))
            .expect("parse dirty b.rs"),
    );
    let a_field_off = byte_of_sub(&dirty_a, "pub x: u32", "x");
    let refs_a = eng
        .find_refs_with_overlay(&a_rs, a_field_off, Some(&dirty_a), Some(&dirty_ab), 0)
        .unwrap();
    assert!(
        refs_a.hits.iter().any(|h| h.snippet.contains("sa.x")),
        "a::State::x must find sa.x: {:?}",
        refs_a.hits
    );
    assert!(
        !refs_a.hits.iter().any(|h| std::path::Path::new(&h.file)
            .file_name()
            .and_then(|n| n.to_str())
            == Some("b.rs")),
        "dirty b::State::x must NEVER leak into a::State::x refs: {:?}",
        refs_a.hits
    );
    assert!(
        !refs_a.hits.iter().any(|h| h.snippet.contains("t.x")),
        "unresolved generic receiver `t.x` must NEVER false-match a::State::x: {:?}",
        refs_a.hits
    );
    assert!(
        refs_a
            .incomplete
            .iter()
            .any(|r| r == "receiver_type_unresolved"),
        "unresolved generic `t.x` must mark receiver_type_unresolved: {:?}",
        refs_a.incomplete
    );

    // Rename `a::State::run` across dirty `a.rs` + `b.rs` (no unresolved `t.run()` in lib.rs):
    // must rename ONLY `a::State::run` & `sa.run()`, NEVER touching `b.rs` or `sb.run()`!
    let a_run_off = byte_of_sub(&dirty_a, "pub fn run(&self)", "run");
    let rn_run = eng
        .workspace_rename_checked_with_overlay(
            &a_rs,
            a_run_off,
            "run_a",
            Some(&dirty_a),
            Some(&dirty_ab),
            None,
        )
        .unwrap();
    match rn_run {
        rsym_resolve::WorkspaceRenameOutcome::Edits(edits) => {
            assert!(
                edits.iter().any(|e| e.file.ends_with("a.rs")),
                "must edit a.rs: {edits:?}"
            );
            assert!(
                edits.iter().any(|e| e.file.ends_with("lib.rs")),
                "must edit sa.run() in lib.rs: {edits:?}"
            );
            assert!(
                !edits
                    .iter()
                    .any(|e| e.file.file_name().and_then(|n| n.to_str()) == Some("b.rs")),
                "must NEVER edit dirty b.rs when renaming a::State::run: {edits:?}"
            );
            let lib_edits: Vec<_> = edits
                .iter()
                .filter(|e| e.file.ends_with("lib.rs"))
                .collect();
            assert_eq!(
                lib_edits.len(),
                1,
                "must edit ONLY sa.run(), not sb.run(): {lib_edits:?}"
            );
        }
        other => panic!("expected verified rename edits for a::State::run, got: {other:?}"),
    }

    // 2. Nested record pattern `Some(WrapTarget::RecordField { ... }) =>` fill_struct_fields.
    let pat_brace = lib_src.find("Some(WrapTarget::RecordField {").unwrap()
        + "Some(WrapTarget::RecordField {".len();
    let pat_acts = eng.structural_code_actions_at_offset(&lib_rs, pat_brace as u32, None, None);
    let pat_act = pat_acts
        .iter()
        .find(|a| a.title.contains("Fill missing fields"))
        .expect("must offer fill_struct_fields on nested record pattern");
    let pat_edit = &pat_act.edits[0].new_text;
    assert!(
        pat_edit.contains("field_name") && !pat_edit.contains("todo!()"),
        "nested record pattern must emit pattern field shorthand, NEVER `todo!()`: {pat_edit:?}"
    );

    // 3. Associated type safe handling (`UnifyKeyLike`):
    //    - `TyKey<'a>` with `PhantomData<TypeVarVal<'a>>` derives `type Value = TypeVarVal<'a>;`
    //    - `AmbigKey` with multiple competing `UnifyValLike` impls refuses broken `type Value = ();`!
    let tykey_off = lib_src
        .find("impl<'a> UnifyKeyLike for TyKey<'a> {")
        .unwrap() as u32
        + "impl<'a> UnifyKeyLike for TyKey<'a> {".len() as u32;
    let tykey_acts = eng.structural_code_actions_at_offset(&lib_rs, tykey_off, None, None);
    let tykey_act = tykey_acts
        .iter()
        .find(|a| a.title == "Implement missing members")
        .expect("TyKey<'a> with PhantomData<TypeVarVal<'a>> must offer Implement missing members");
    assert!(
        tykey_act.edits[0]
            .new_text
            .contains("type Value = TypeVarVal<'a>;"),
        "must derive TypeVarVal<'a> from PhantomData + impl UnifyValLike: {}",
        tykey_act.edits[0].new_text
    );
    let ambig_off = lib_src.find("impl UnifyKeyLike for AmbigKey {").unwrap() as u32
        + "impl UnifyKeyLike for AmbigKey {".len() as u32;
    let ambig_acts = eng.structural_code_actions_at_offset(&lib_rs, ambig_off, None, None);
    assert!(
        !ambig_acts
            .iter()
            .any(|a| a.title == "Implement missing members"
                && a.edits[0].new_text.contains("type Value = ();")),
        "ambiguous domain-bounded associated type must NEVER emit broken `type Value = ();`: {ambig_acts:?}"
    );

    // 4. `fill_match_arms` on early-return `let home = match maybe_home() { None => return ... }; path.replace("~", &home)`
    //    must emit sized ref placeholder `{ let v: &_ = todo!(); v }` instead of bare `todo!()` (prevents E0277 on `str`).
    let m_off = byte_of_sub(lib_src, "let home = match maybe_home() {", "{");
    let m_acts = eng.structural_code_actions_at_offset(&lib_rs, m_off, None, None);
    let m_act = m_acts
        .iter()
        .find(|a| a.title == "Fill match arms")
        .expect("must offer Fill match arms on expand_tilde_like");
    assert!(
        m_act.edits[0].new_text.contains("let v: &_ = todo!(); v"),
        "diverging match feeding `&home` -> `&str` must emit sized ref placeholder: {}",
        m_act.edits[0].new_text
    );

    // 5. Inherent-over-blanket dot completion ranking (`base.` on `CfgOptionsLike`):
    //    `eval_str`, `with_crate_features`, `eval_partial` MUST rank strictly ABOVE `clone` / `into`!
    let dot_src = lib_src.replace("let _ = base.eval_str(\"a\");", "let _ = base.;");
    let dot_off = dot_src.find("let _ = base.;").unwrap() as u32 + "let _ = base.".len() as u32;
    let dot_comp = eng
        .complete_with_overlay_cancel(&lib_rs, dot_off, Some(&dot_src), None, 64, None)
        .unwrap();
    let dot_labels: Vec<&str> = dot_comp.items.iter().map(|c| c.label.as_str()).collect();
    let pos_eval = dot_labels
        .iter()
        .position(|&l| l == "eval_str")
        .expect("eval_str present");
    let pos_with = dot_labels
        .iter()
        .position(|&l| l == "with_crate_features")
        .expect("with_crate_features present");
    if let Some(pos_clone) = dot_labels.iter().position(|&l| l == "clone") {
        assert!(
            pos_eval < pos_clone && pos_with < pos_clone,
            "inherent methods must rank strictly above universal blanket `clone`: top10={:?}",
            &dot_labels[..dot_labels.len().min(10)]
        );
    }
    if let Some(pos_into) = dot_labels.iter().position(|&l| l == "into") {
        assert!(
            pos_eval < pos_into && pos_with < pos_into,
            "inherent methods must rank strictly above universal blanket `into`: top10={:?}",
            &dot_labels[..dot_labels.len().min(10)]
        );
    }

    // 6. Call-arg expected-type completion ranking:
    //    6a) Dot completion inside `take_label(1, m.)` ranks `label_name() -> String` #1 over `alpha_count() -> usize`.
    let arg_dot_src = lib_src.replace("take_label(1, m.alpha_count());", "take_label(1, m.);");
    let arg_dot_off =
        arg_dot_src.find("take_label(1, m.);").unwrap() as u32 + "take_label(1, m.".len() as u32;
    let arg_dot_comp = eng
        .complete_with_overlay_cancel(&lib_rs, arg_dot_off, Some(&arg_dot_src), None, 64, None)
        .unwrap();
    let arg_dot_labels: Vec<&str> = arg_dot_comp
        .items
        .iter()
        .map(|c| c.label.as_str())
        .collect();
    assert_eq!(
        arg_dot_labels.first().copied(),
        Some("label_name"),
        "call-arg expected String must rank `label_name` #1 above `alpha_count`: {:?}",
        &arg_dot_labels[..arg_dot_labels.len().min(6)]
    );

    //    6b) Ident completion inside generic method call `h.set_val(|)` (`Holder<String>::set_val(T)`)
    //        ranks `zzz_label: String` ABOVE `aaa_count: usize`!
    let arg_ident_src = lib_src.replace("h.set_val(zzz_label);", "h.set_val();");
    let arg_ident_off =
        arg_ident_src.find("h.set_val();").unwrap() as u32 + "h.set_val(".len() as u32;
    let arg_ident_comp = eng
        .complete_with_overlay_cancel(&lib_rs, arg_ident_off, Some(&arg_ident_src), None, 64, None)
        .unwrap();
    let arg_ident_labels: Vec<&str> = arg_ident_comp
        .items
        .iter()
        .map(|c| c.label.as_str())
        .collect();
    let pos_zzz = arg_ident_labels
        .iter()
        .position(|&l| l == "zzz_label")
        .expect("zzz_label present");
    let pos_aaa = arg_ident_labels
        .iter()
        .position(|&l| l == "aaa_count")
        .expect("aaa_count present");
    assert!(
        pos_zzz < pos_aaa,
        "substituted Holder<String>::set_val(T) must rank `zzz_label: String` above `aaa_count: usize`: {:?}",
        &arg_ident_labels[..arg_ident_labels.len().min(8)]
    );

    // 7. Iterator `.map().collect()` backward expected-type propagation:
    let names_h = eng
        .hover_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "let names: Vec<String>", "names"),
            None,
        )
        .unwrap()
        .expect("names hover");
    assert_eq!(names_h.instantiated_type.as_deref(), Some("Vec<String>"));
    let into_in_map_h = eng
        .hover_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "xs.iter().map(|x| x.into()).collect()", "into"),
            None,
        )
        .unwrap()
        .expect("x.into() inside .map().collect() hover");
    assert_eq!(
        into_in_map_h.instantiated_type.as_deref(),
        Some("fn() -> String"),
        "backward expected-type propagation must infer `x.into()` as `fn() -> String`: {into_in_map_h:?}"
    );
    let unwrap_in_map_h = eng
        .hover_at_offset(
            &lib_rs,
            byte_of_sub(
                lib_src,
                "strs.iter().map(|s| s.parse().unwrap()).collect::<Vec<u32>>()",
                "unwrap",
            ),
            None,
        )
        .unwrap()
        .expect("s.parse().unwrap() inside .map().collect::<Vec<u32>>() hover");
    assert_eq!(
        unwrap_in_map_h.instantiated_type.as_deref(),
        Some("fn() -> u32"),
        "backward expected-type propagation from turbofish collect::<Vec<u32>> must infer `fn() -> u32`: {unwrap_in_map_h:?}"
    );
    let ok_into_h = eng
        .hover_at_offset(
            &lib_rs,
            byte_of_sub(lib_src, "xs.iter().map(|x| Ok(x.into())).collect()", "into"),
            None,
        )
        .unwrap()
        .expect("x.into() inside Result<Vec<String>, ErrKind> collect hover");
    assert_eq!(
        ok_into_h.instantiated_type.as_deref(),
        Some("fn() -> String"),
        "backward expected-type propagation through Result<Vec<String>, E> must infer `fn() -> String`: {ok_into_h:?}"
    );
    let filter_map_into_h = eng
        .hover_at_offset(
            &lib_rs,
            byte_of_sub(
                lib_src,
                "xs.iter().filter_map(|x| Some(x.into())).collect()",
                "into",
            ),
            None,
        )
        .unwrap()
        .expect("x.into() inside .filter_map().collect() hover");
    assert_eq!(
        filter_map_into_h.instantiated_type.as_deref(),
        Some("fn() -> String"),
        "backward expected-type propagation through .filter_map() must infer `fn() -> String`: {filter_map_into_h:?}"
    );
    let flat_map_into_h = eng
        .hover_at_offset(
            &lib_rs,
            byte_of_sub(
                lib_src,
                "xs.iter().flat_map(|x| [x.into()]).collect()",
                "into",
            ),
            None,
        )
        .unwrap()
        .expect("x.into() inside .flat_map().collect() hover");
    assert_eq!(
        flat_map_into_h.instantiated_type.as_deref(),
        Some("fn() -> String"),
        "backward expected-type propagation through .flat_map() must infer `fn() -> String`: {flat_map_into_h:?}"
    );

    // 8. Batched `collect_impl_self_ty_tokens_for_header_hits` matches single-hit version.
    let imp1 = lib_src.find("impl CfgOptionsLike {").unwrap() as u32 + "impl ".len() as u32;
    let imp2 = lib_src.rfind("impl CfgOptionsLike {").unwrap() as u32 + "impl ".len() as u32;
    let mut single_combined =
        rsym_resolve::collect_impl_self_ty_tokens_for_header_hit(lib_src, imp1);
    single_combined.extend(rsym_resolve::collect_impl_self_ty_tokens_for_header_hit(
        lib_src, imp2,
    ));
    single_combined.sort_unstable();
    single_combined.dedup();
    let batched = rsym_resolve::collect_impl_self_ty_tokens_for_header_hits(lib_src, &[imp1, imp2]);
    assert_eq!(
        batched, single_combined,
        "batched impl Self token helper must match single-hit helper exactly"
    );

    // 9. Cooperative cancellation on viewport inlay hints & goto_impl returns immediately when canceled.
    let canceled = AtomicBool::new(true);
    let hints_canceled = eng
        .inlay_hints_with_overlay_cancel(
            &lib_rs,
            0,
            lib_src.len() as u32,
            None,
            None,
            Some(&canceled),
        )
        .unwrap();
    assert!(
        hints_canceled.is_empty(),
        "canceled inlay hints must stop cleanly"
    );
    let cfg_def_off = byte_of_sub(lib_src, "pub struct CfgOptionsLike", "CfgOptionsLike");
    let mut loc_cache = rsym_resolve::EphemeralLineCache::default();
    let impls_canceled = eng
        .goto_impl_with_overlay_cancel_cache(
            &lib_rs,
            cfg_def_off,
            None,
            None,
            0,
            Some(&canceled),
            &mut loc_cache,
        )
        .unwrap();
    assert!(
        impls_canceled.is_empty(),
        "canceled goto_impl must stop cleanly"
    );

    // 10. Same-length disk replacement on a clean non-overlay workspace file MUST refuse rename!
    //     Overwrite `b.rs` with an EXACT same-length string after indexing (`pub x: u32` -> `pub y: u32`)
    //     and attempt a clean-disk rename of `a::State::run` without overlays.
    let same_len_b = mod_b_src.replace("pub x: u32", "pub y: u32");
    assert_eq!(same_len_b.len(), mod_b_src.len());
    // Ensure mtime advances strictly past world.ridx on filesystems with coarse tick granularity.
    std::thread::sleep(std::time::Duration::from_millis(20));
    fs::write(&b_rs, &same_len_b).unwrap();
    let rn_stale = eng
        .workspace_rename_checked_with_overlay(
            &a_rs,
            byte_of_sub(mod_a_src, "pub fn run(&self)", "run"),
            "run_v2",
            None,
            None,
            None,
        )
        .unwrap();
    assert!(
        matches!(rn_stale, rsym_resolve::WorkspaceRenameOutcome::Refused(_)),
        "same-length disk replacement must refuse cross-file rename fail-closed: {rn_stale:?}"
    );
}

#[test]
fn p0_p1_review_regressions_private_cfg_plan_blake3_generic_impl_rpitit_and_collect_try() {
    let tmp = TempWs::new("p0-p1-review-regressions");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"review_reg\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();

    let cfg_rs = ws.join("src/cfg_mod.rs");
    let cfg_src = r#"#[derive(Clone)]
pub struct EncapCfg {
    secret: u32,
}
impl EncapCfg {
    pub fn eval_str(&self, _expr: &str) -> bool { self.secret > 0 }
    pub fn with_crate_features(&self) -> Self { Self { secret: self.secret } }
    pub fn eval_partial(&self) -> u32 { self.secret }
}
"#;
    fs::write(&cfg_rs, cfg_src).unwrap();

    let lib_rs = ws.join("src/lib.rs");
    let lib_src = r#"pub mod cfg_mod;
use std::marker::PhantomData;

pub fn clone_popularity_noise(c: &cfg_mod::EncapCfg) {
    let _1 = c.clone();
    let _2 = c.clone();
    let _3 = c.clone();
    let _4 = c.clone();
    let _5: cfg_mod::EncapCfg = c.clone().into();
}
pub fn take_owned_cfg(_cfg: cfg_mod::EncapCfg) {}
pub fn zed_t11_private_fields_probe(base: &cfg_mod::EncapCfg) {
    let _ = base.eval_str("a");
    take_owned_cfg(base.clone());
}

pub struct Boxed<T>(pub T);
impl Boxed<u32> {
    pub fn ping(&self) -> u32 { self.0 }
}
impl Boxed<String> {
    pub fn ping(&self) -> usize { self.0.len() }
}
pub fn use_boxed(a: &Boxed<u32>, b: &Boxed<String>) {
    let _ = a.ping();
    let _ = b.ping();
}

pub trait UnifyVal {}
pub struct Val<'a>(&'a str);
impl<'a> UnifyVal for Val<'a> {}
pub trait UnifyKey {
    type Value: UnifyVal;
    fn tag() -> &'static str;
}
#[derive(Copy, Clone)]
pub struct TupleKey<'a>(pub u32, PhantomData<Val<'a>>);
impl<'a> UnifyKey for TupleKey<'a> {}

pub struct Wrap<T>(pub T);
pub trait FieldSource {
    fn all_field_tys(self) -> Wrap<impl IntoIterator<Item = u32>>;
}
pub struct MySource;
impl FieldSource for MySource {}

pub struct MyErr;
pub struct Tag {
    pub raw: u32,
}
impl From<u32> for Tag {
    fn from(raw: u32) -> Self { Self { raw } }
}
impl Tag {
    pub fn tag_code(&self) -> u32 { self.raw }
}
pub fn collect_wildcard_and_try_backprop(xs: &[u32]) -> Result<Vec<Tag>, MyErr> {
    let v1: Vec<Tag> = xs.iter().copied().map(|x| x.into()).collect::<Vec<_>>();
    let v2: Vec<Tag> = xs.iter().copied().map(|x| Ok(x.into())).collect()?;
    let _ = v1[0].tag_code();
    Ok(v2)
}
"#;
    fs::write(&lib_rs, lib_src).unwrap();

    let world_path = tmp.0.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.0.join("shards"),
        include_std: true,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let eng = NavEngine::open(&world_path).unwrap();

    // 1. Exact Zed T11 bug: `EncapCfg` has ONLY private fields (`sort_tier == 1` Tier-2 inherent
    //    methods, zero visible fields!). Inherent methods MUST rank strictly above `clone`/`into`.
    let dot_off = byte_of_sub(lib_src, "let _ = base.eval_str", "eval_str");
    let dot_masked = format!(
        "{}{}",
        &lib_src[..dot_off as usize],
        &lib_src[dot_off as usize + "eval_str".len()..]
    );
    let mut ov = rsym_resolve::DirtyOverlay::new();
    ov.insert(
        eng.parse_overlay_file(&lib_rs, Arc::from(dot_masked.as_str()))
            .unwrap(),
    );
    let comp = eng
        .complete_with_overlay_cancel(&lib_rs, dot_off, Some(&dot_masked), Some(&ov), 32, None)
        .unwrap();
    let labels: Vec<&str> = comp.items.iter().map(|c| c.label.as_str()).collect();
    let eval_pos = labels
        .iter()
        .position(|&l| l == "eval_str")
        .expect("eval_str present");
    let clone_pos = labels
        .iter()
        .position(|&l| l == "clone")
        .expect("clone present");
    assert!(
        eval_pos < clone_pos,
        "encapsulated struct inherent methods (tier 1) must rank above blanket clone: top10={:?}",
        &labels[..labels.len().min(10)]
    );
    assert!(
        !labels
            .iter()
            .take(3)
            .any(|&l| matches!(l, "clone" | "into" | "borrow" | "try_into")),
        "top3 for EncapCfg must be inherent methods, got {:?}",
        &labels[..labels.len().min(6)]
    );

    // 1b. When owned `EncapCfg` IS explicitly expected (`take_owned_cfg(base.|)`), `clone` is NOT
    //     demoted below unrelated methods.
    let owned_off = byte_of_sub(lib_src, "take_owned_cfg(base.clone())", "clone");
    let owned_masked = format!(
        "{}{}",
        &lib_src[..owned_off as usize],
        &lib_src[owned_off as usize + "clone".len()..]
    );
    let mut ov_owned = rsym_resolve::DirtyOverlay::new();
    ov_owned.insert(
        eng.parse_overlay_file(&lib_rs, Arc::from(owned_masked.as_str()))
            .unwrap(),
    );
    let comp_owned = eng
        .complete_with_overlay_cancel(
            &lib_rs,
            owned_off,
            Some(&owned_masked),
            Some(&ov_owned),
            32,
            None,
        )
        .unwrap();
    let owned_top5: Vec<&str> = comp_owned
        .items
        .iter()
        .take(5)
        .map(|c| c.label.as_str())
        .collect();
    assert!(
        owned_top5.contains(&"clone"),
        "explicit owned expected type must allow `clone` in top5: {owned_top5:?}"
    );

    // 2. Generic impl container isolation (`impl Boxed<u32>::ping` vs `impl Boxed<String>::ping`)
    //    under dirty overlay.
    let dirty_lib = format!("{lib_src}\n// dirty comment\n");
    let mut ov_box = rsym_resolve::DirtyOverlay::new();
    ov_box.insert(
        eng.parse_overlay_file(&lib_rs, Arc::from(dirty_lib.as_str()))
            .unwrap(),
    );
    let ping_u32_off = byte_of_sub(&dirty_lib, "pub fn ping(&self) -> u32", "ping");
    let refs_u32 = eng
        .find_refs_with_overlay(&lib_rs, ping_u32_off, Some(&dirty_lib), Some(&ov_box), 0)
        .unwrap();
    let call_a_line = dirty_lib[..byte_of_sub(&dirty_lib, "let _ = a.ping();", "ping") as usize]
        .lines()
        .count() as u32;
    let call_b_line = dirty_lib[..byte_of_sub(&dirty_lib, "let _ = b.ping();", "ping") as usize]
        .lines()
        .count() as u32;
    assert!(
        refs_u32.hits.iter().any(|h| h.line == call_a_line),
        "must find a.ping() for Boxed<u32>::ping: {:?}",
        refs_u32.hits
    );
    assert!(
        !refs_u32.hits.iter().any(|h| h.line == call_b_line),
        "must NOT match b.ping() (Boxed<String>::ping) for Boxed<u32>::ping: {:?}",
        refs_u32.hits
    );

    // 3. Attributed tuple struct `#[derive(Copy, Clone)] pub struct TupleKey<'a>(...)` derives
    //    `type Value = Val<'a>;` AND RPITIT `Wrap<impl IntoIterator<Item = u32>>` refines cleanly.
    let tk_off = byte_of_sub(lib_src, "impl<'a> UnifyKey for TupleKey<'a> {}", "{") + 1;
    let tk_acts = eng.structural_code_actions_at_offset(&lib_rs, tk_off, None, None);
    let tk_txt = &tk_acts
        .iter()
        .find(|a| a.title == "Implement missing members")
        .expect("must offer Implement missing members for TupleKey")
        .edits[0]
        .new_text;
    assert!(
        tk_txt.contains("type Value = Val<'a>;"),
        "attributed tuple struct with PhantomData<Val<'a>> must derive Val<'a>: {tk_txt}"
    );
    let rpit_off = byte_of_sub(lib_src, "impl FieldSource for MySource {}", "{") + 1;
    let rpit_acts = eng.structural_code_actions_at_offset(&lib_rs, rpit_off, None, None);
    let rpit_txt = &rpit_acts
        .iter()
        .find(|a| a.title == "Implement missing members")
        .expect("must offer Implement missing members for FieldSource")
        .edits[0]
        .new_text;
    assert!(
        rpit_txt.contains("Wrap<core::iter::Empty<u32>>"),
        "RPITIT impl IntoIterator<Item = u32> must refine to core::iter::Empty<u32>: {rpit_txt}"
    );

    // 4. Iterator `.collect::<Vec<_>>()` and `.collect()?` backward expected-type propagation
    //    must flow `Tag` directly into `x.into()` inside both closures!
    for needle in [
        "xs.iter().copied().map(|x| x.into()).collect::<Vec<_>>()",
        "xs.iter().copied().map(|x| Ok(x.into())).collect()?",
    ] {
        let hov = eng
            .hover_at_offset(&lib_rs, byte_of_sub(lib_src, needle, "into"), None)
            .unwrap()
            .expect("expected hover on x.into() inside collect closure");
        assert_eq!(
            hov.instantiated_type.as_deref(),
            Some("fn() -> Tag"),
            "collect backprop must propagate `Tag` into `{needle}`: {hov:?}"
        );
    }

    // 5. Rename BLAKE3 disk verification:
    //    (a) Rewriting `cfg_mod.rs` with IDENTICAL bytes (bumping mtime!) MUST NOT falsely refuse!
    std::thread::sleep(std::time::Duration::from_millis(20));
    fs::write(&cfg_rs, cfg_src).unwrap();
    let rn_same_bytes = eng
        .workspace_rename_checked_with_overlay(
            &cfg_rs,
            byte_of_sub(cfg_src, "pub fn eval_partial", "eval_partial"),
            "eval_partial_v2",
            None,
            None,
            None,
        )
        .unwrap();
    assert!(
        matches!(
            rn_same_bytes,
            rsym_resolve::WorkspaceRenameOutcome::Edits(_)
        ),
        "touching a file with identical bytes (mtime-only bump) must NOT falsely refuse rename: {rn_same_bytes:?}"
    );

    //    (b) Rewriting `cfg_mod.rs` with same-length DIFFERENT bytes MUST refuse via BLAKE3!
    let mutated_cfg = cfg_src.replace("secret: u32", "hidden: u32");
    assert_eq!(mutated_cfg.len(), cfg_src.len());
    fs::write(&cfg_rs, &mutated_cfg).unwrap();
    let rn_mutated = eng
        .workspace_rename_checked_with_overlay(
            &cfg_rs,
            byte_of_sub(cfg_src, "pub fn eval_partial", "eval_partial"),
            "eval_partial_v2",
            None,
            None,
            None,
        )
        .unwrap();
    assert!(
        matches!(rn_mutated, rsym_resolve::WorkspaceRenameOutcome::Refused(_)),
        "same-length content edit must refuse cross-file rename via BLAKE3: {rn_mutated:?}"
    );

    //    (c) Restoring identical bytes then deleting `world.ridx` MUST fail closed!
    fs::write(&cfg_rs, cfg_src).unwrap();
    fs::remove_file(&world_path).unwrap();
    let rn_deleted_world = eng
        .workspace_rename_checked_with_overlay(
            &cfg_rs,
            byte_of_sub(cfg_src, "pub fn eval_partial", "eval_partial"),
            "eval_partial_v2",
            None,
            None,
            None,
        )
        .unwrap();
    assert!(
        matches!(
            rn_deleted_world,
            rsym_resolve::WorkspaceRenameOutcome::Refused(_)
        ),
        "deleting world.ridx on disk must fail closed on cross-file rename: {rn_deleted_world:?}"
    );
}

#[test]
fn track3_certainty_constraints_supertraits_and_ast_patterns() {
    let tmp = TempWs::new("track3");
    let root = &tmp.0;
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(
        root.join("Cargo.toml"),
        r#"[package]
name = "t3_demo"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();

    let lib_src = r#"
pub struct Item {
    pub id: u32,
}
impl Item {
    pub fn value(&self) -> u32 { self.id }
    pub fn ok_val(&self) -> u32 { self.id }
}

pub struct Payload {
    pub tag: u32,
}
impl Payload {
    pub fn read_tag(&self) -> u32 { self.tag }
}

pub struct Tx<T>(core::marker::PhantomData<T>);
pub struct Rx<T>(core::marker::PhantomData<T>);
impl<T> Tx<T> {
    pub fn send(&self, _v: T) {}
}
impl<T> Rx<T> {
    pub fn recv(&self) -> T { loop {} }
}
pub fn make_channel<T>() -> (Tx<T>, Rx<T>) {
    (Tx(core::marker::PhantomData), Rx(core::marker::PhantomData))
}

// --- 1. Cold-vs-warm MethodProbeHit cache consistency under Certainty::Maybe deep normalization ---
pub trait Assoc {
    type Out;
}
pub trait AmbigMarker {}
pub struct DeepWrap<T>(pub T);
impl<T: AmbigMarker> Assoc for DeepWrap<T> {
    type Out = TargetA;
}
pub struct TargetA;
impl TargetA {
    pub fn ambig_method(&self) -> u32 { 1 }
}
pub struct AmbigSeed;
impl AmbigMarker for AmbigSeed {}
pub struct OtherSeed;
impl AmbigMarker for OtherSeed {}
pub fn get_ambig_out<T: Assoc>() -> T::Out { loop {} }

pub fn test_cold_vs_warm_probe_cache<T: Assoc>(x: <DeepWrap<T> as Assoc>::Out) -> u32 {
    // Same receiver type + method probed TWICE in one function: both cold and warm hits must
    // preserve non-strict certainty if normalization was `Certainty::Maybe`.
    let a = x.ambig_method();
    let b = x.ambig_method();
    a + b
}

// --- 2. Speculative `.collect::<Vec<TargetSpec>>()` fallback separation ---
pub struct TargetSpec;
impl TargetSpec {
    pub fn spec_ping(&self) -> u32 { 42 }
}
pub fn test_speculative_collect_fallback() -> u32 {
    let items = unknown_stream_producer().collect::<Vec<TargetSpec>>();
    // Hover may still see `Vec<TargetSpec>`, but strict find_refs on `TargetSpec::spec_ping`
    // MUST NOT verify a call derived from a speculative unknown-receiver `.collect::<T>()`!
    items[0].spec_ping()
}

// --- 3. Real Rust chains: Result<Vec<_>, _>?, future.await?.method(), stream.filter_map().next().await ---
pub type MyResult<T> = Result<T, MyErr>;
pub struct MyErr;
impl MyErr {
    pub fn code(&self) -> u32 { 9 }
}

pub trait Future {
    type Output;
}
pub struct ReadyFut<T>(pub T);
impl<T> Future for ReadyFut<T> {
    type Output = T;
}
pub fn make_fut() -> ReadyFut<MyResult<Item>> {
    ReadyFut(Ok(Item { id: 1 }))
}
pub async fn test_future_await_try_chain() -> MyResult<u32> {
    let v = make_fut().await?.ok_val();
    Ok(v)
}

pub trait Stream {
    type Item;
}
pub struct FilterMapStream<S, F>(S, F);
pub struct NextFut<S>(S);
impl<S: Stream> Future for NextFut<S> {
    type Output = Option<S::Item>;
}
pub trait StreamExt: Stream + Sized {
    fn filter_map<B, F>(self, f: F) -> FilterMapStream<Self, F>
    where
        F: FnMut(Self::Item) -> Option<B>,
    {
        FilterMapStream(self, f)
    }
    fn next(&mut self) -> NextFut<&mut Self> {
        NextFut(self)
    }
}
impl<S: Stream> StreamExt for S {}
impl<S: Stream, B, F: FnMut(S::Item) -> Option<B>> Stream for FilterMapStream<S, F> {
    type Item = B;
}
pub struct ItemStream;
impl Stream for ItemStream {
    type Item = Item;
}
pub async fn test_stream_filter_map_next_await(s: ItemStream) -> Option<u32> {
    let mut mapped = s.filter_map(|it| Some(Payload { tag: it.value() }));
    let got = mapped.next().await;
    got.map(|p| p.read_tag())
}

pub fn test_iter_map_collect_result_try(xs: Vec<Item>) -> MyResult<Vec<u32>> {
    let out = xs
        .iter()
        .map(|it| -> MyResult<u32> { Ok(it.value()) })
        .collect::<MyResult<Vec<_>>>()?;
    let _len = out.len();
    Ok(out)
}

pub fn test_deferred_channel_and_option_honesty() -> u32 {
    let (tx, rx) = make_channel();
    let _unconstrained_none = None;
    let mut refined_opt = None;
    refined_opt = Some(Payload { tag: 7 });
    tx.send(Payload { tag: 5 });
    let a = rx.recv().read_tag();
    let b = refined_opt.unwrap().read_tag();
    a + b
}

// --- 4. Warm Tier2Session generic-wrapper impl dependency consistency (`Wrapper<A>` then `Wrapper<B>`) ---
pub trait InnerIo {
    fn flush_inner(&self);
}
pub trait OuterIo {
    fn do_outer(&self);
}
pub struct WrapperIo<W>(pub W);
impl<W: InnerIo> OuterIo for WrapperIo<W> {
    fn do_outer(&self) { self.0.flush_inner(); }
}
pub struct DevA;
pub struct DevB;
impl InnerIo for DevA { fn flush_inner(&self) {} }
impl InnerIo for DevB { fn flush_inner(&self) {} }
pub fn use_dev_a(w: WrapperIo<DevA>) { w.do_outer(); }
pub fn use_dev_b(w: WrapperIo<DevB>) { w.do_outer(); }

// --- 5. GlobalDefId supertrait identity vs cross-module short-name collision + fn-local alias + if let ---
pub mod real_traits {
    pub trait Base {
        fn ping(&self);
    }
    pub trait Sub: Base {}
}
pub mod fake_traits {
    pub trait Base {
        fn ping(&self);
    }
    pub trait Sub: Base {}
}
pub fn call_real_sub<T: real_traits::Sub>(x: &T) {
    use real_traits::Base;
    x.ping();
}
pub fn call_fake_sub<T: fake_traits::Sub>(x: &T) {
    use fake_traits::Base;
    x.ping();
}

pub enum HandleKind {
    Current(u32),
    Multi(u32),
}
pub fn test_if_let_and_fn_local_alias(h: &HandleKind) -> u32 {
    use HandleKind as HK;
    let _k = HK::Multi(1);
    if let HandleKind::Current(v) = h {
        *v
    } else {
        0
    }
}

// --- 6. AST-based irrefutable pattern checks in `fill_match_arms` ---
pub enum AstPatEnum {
    Unit,
    Wrap(Option<u32>),
    Pair((u32, u32)),
    Struct { opt: Option<u32>, val: u32 },
}
pub fn match_refutable_payload(e: AstPatEnum) -> u32 {
    match e {
        // Refutable payload `Some(v)` does NOT cover `Wrap` (None is uncovered)!
        AstPatEnum::Wrap(Some(v)) => v,
        // Irrefutable tuple payload + comment + `@` binding covers `Pair` and `Unit`!
        _u @ AstPatEnum::Unit /* inline comment */ | AstPatEnum::Pair((a, _)) => 0,
        AstPatEnum::Struct { opt: Some(x), val } => x + val,
    }
}
pub fn match_irrefutable_all(e: AstPatEnum) -> u32 {
    match e {
        AstPatEnum::Unit => 0,
        AstPatEnum::Wrap(ref _w) => 1,
        AstPatEnum::Pair((a, b)) => a + b,
        AstPatEnum::Struct { opt: _, ref mut val } => *val,
    }
}

// --- 7. Lifetime-universal trait impl assoc-type placeholder (`implement_missing_members`) ---
pub trait MyVariantAccess<'de> {
    fn unit_variant(self);
}
pub trait MyEnumAccess<'de> {
    type Variant: MyVariantAccess<'de>;
    fn next_variant(self) -> Self::Variant;
}
pub struct MyUnitVariant;
impl<'de> MyVariantAccess<'de> for MyUnitVariant {
    fn unit_variant(self) {}
}
pub struct MyEnumDe<'de>(pub &'de str);
impl<'de> MyEnumAccess<'de> for MyEnumDe<'de> {}

pub trait MyBorrowedBound {}
pub struct MyBorrowedVal<'a>(pub &'a str);
impl<'a> MyBorrowedBound for MyBorrowedVal<'a> {}
pub trait MyNeedsBorrowed {
    type Val: MyBorrowedBound;
}
pub struct MyOwnerNoLt;
impl MyNeedsBorrowed for MyOwnerNoLt {}
"#;
    let lib_rs = root.join("src/lib.rs");
    fs::write(&lib_rs, lib_src).unwrap();

    let world_path = root.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: root.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: root.join("shards"),
        include_std: true,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let eng = NavEngine::open(&world_path).unwrap();

    // 1. Cold-vs-warm MethodProbeHit cache consistency:
    // Both `let a = x.ambig_method()` and `let b = x.ambig_method()` in `test_cold_vs_warm_probe_cache`
    // must be treated identically by strict find_refs (zero divergence between 1st and 2nd call!).
    let ambig_def_off = byte_of_sub(lib_src, "pub fn ambig_method", "ambig_method");
    let ambig_refs = eng
        .find_refs_at_offset(&lib_rs, ambig_def_off, None, 0)
        .unwrap();
    let has_a = ambig_refs
        .hits
        .iter()
        .any(|h| h.snippet.contains("let a = x.ambig_method()"));
    let has_b = ambig_refs
        .hits
        .iter()
        .any(|h| h.snippet.contains("let b = x.ambig_method()"));
    assert_eq!(
        has_a, has_b,
        "cold (1st) and warm (2nd) MethodProbeHit cache entries MUST agree on certainty: {:?}",
        ambig_refs.hits
    );

    // 2. Speculative `.collect::<Vec<TargetSpec>>()` fallback separation:
    // Strict `find_refs` on `TargetSpec::spec_ping` MUST NOT include `items[0].spec_ping()`!
    let spec_def_off = byte_of_sub(lib_src, "pub fn spec_ping", "spec_ping");
    let spec_refs = eng
        .find_refs_at_offset(&lib_rs, spec_def_off, None, 0)
        .unwrap();
    assert!(
        !spec_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("items[0].spec_ping()")),
        "strict find_refs must reject speculative unknown-receiver `.collect::<T>()` call: {:?}",
        spec_refs.hits
    );
    // Meanwhile Hover on `items` still surfaces the speculative `Vec<TargetSpec>` display hint.
    let items_off = byte_of_sub(lib_src, "let items = unknown_stream_producer()", "items");
    let items_hover = eng.hover_at_offset(&lib_rs, items_off, None).unwrap();
    assert!(
        items_hover
            .as_ref()
            .is_some_and(|h| h.def.signature.contains("TargetSpec")),
        "hover should still surface speculative turbofish type: {items_hover:?}"
    );

    // 3. Real Rust chains:
    // (a) `make_fut().await?.ok_val()` resolves to `Item::ok_val`.
    let ok_val_call = byte_of_sub(lib_src, "make_fut().await?.ok_val()", "ok_val");
    let ok_val_defs = eng.goto_def_at_offset(&lib_rs, ok_val_call, None).unwrap();
    assert!(
        ok_val_defs.iter().any(|d| d.name == "ok_val"),
        "future.await?.ok_val() should resolve to Item::ok_val: {ok_val_defs:?}"
    );
    // (b) `s.filter_map(|it| Some(Payload { tag: it.value() })).next().await` -> `it: Item` & `p: Payload`.
    let stream_val_call = byte_of_sub(lib_src, "tag: it.value()", "value");
    let stream_val_defs = eng
        .goto_def_at_offset(&lib_rs, stream_val_call, None)
        .unwrap();
    assert!(
        stream_val_defs.iter().any(|d| d.name == "value"),
        "stream.filter_map closure param `it.value()` should resolve via StreamExt supertrait Stream::Item: {stream_val_defs:?}"
    );
    // (c) Deferred channel unification (`let (tx, rx) = make_channel(); tx.send(Payload); rx.recv().read_tag()`).
    let rx_read_off = byte_of_sub(lib_src, "rx.recv().read_tag()", "read_tag");
    let rx_defs = eng.goto_def_at_offset(&lib_rs, rx_read_off, None).unwrap();
    assert!(
        rx_defs.iter().any(|d| d.name == "read_tag"),
        "deferred channel unification must resolve rx.recv().read_tag(): {rx_defs:?}"
    );
    // (d) Honest unconstrained `Option`: `_unconstrained_none` stays `Option<_>` (NOT bare `Option`),
    // while `refined_opt` refines to `Option<Payload>`!
    let uncons_off = byte_of_sub(
        lib_src,
        "let _unconstrained_none = None;",
        "_unconstrained_none",
    );
    let uncons_hover = eng.hover_at_offset(&lib_rs, uncons_off, None).unwrap();
    assert!(
        uncons_hover
            .as_ref()
            .is_some_and(|h| h.def.signature.contains("Option<_>")),
        "unconstrained `None` must honestly remain `Option<_>` (not bare `Option`): {uncons_hover:?}"
    );
    let ref_opt_off = byte_of_sub(
        lib_src,
        "let b = refined_opt.unwrap().read_tag()",
        "read_tag",
    );
    let ref_opt_defs = eng.goto_def_at_offset(&lib_rs, ref_opt_off, None).unwrap();
    assert!(
        ref_opt_defs.iter().any(|d| d.name == "read_tag"),
        "refined `let mut refined_opt = None; refined_opt = Some(Payload)` must resolve read_tag(): {ref_opt_defs:?}"
    );

    // 4. Warm Tier2Session wrapper-impl consistency (`WrapperIo<DevA>` then `WrapperIo<DevB>`):
    let outer_def_off = byte_of_sub(lib_src, "fn do_outer(&self);", "do_outer");
    let outer_refs = eng
        .find_refs_at_offset(&lib_rs, outer_def_off, None, 0)
        .unwrap();
    assert!(
        outer_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("use_dev_a")),
        "missing use_dev_a hit: {:?}",
        outer_refs.hits
    );
    assert!(
        outer_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("use_dev_b")),
        "warm Tier2Session must also resolve WrapperIo<DevB>.do_outer(): {:?}",
        outer_refs.hits
    );

    // 5. GlobalDefId supertrait identity (no cross-module short-name collision) + fn-local alias + if let:
    let real_ping_off = byte_of_sub(
        lib_src,
        "pub mod real_traits {\n    pub trait Base {\n        fn ping(&self);",
        "ping",
    );
    let real_ping_refs = eng
        .find_refs_at_offset(&lib_rs, real_ping_off, None, 0)
        .unwrap();
    assert!(
        real_ping_refs
            .hits
            .iter()
            .any(|h| h.enclosing_fn == "call_real_sub"),
        "real_traits::Base::ping must hit call_real_sub: {:?}",
        real_ping_refs.hits
    );
    assert!(
        !real_ping_refs
            .hits
            .iter()
            .any(|h| h.enclosing_fn == "call_fake_sub"),
        "real_traits::Base::ping MUST NOT falsely match fake_traits::Sub::Base: {:?}",
        real_ping_refs.hits
    );
    let hk_def_off = byte_of_sub(lib_src, "pub enum HandleKind", "HandleKind");
    let hk_refs = eng
        .find_refs_at_offset(&lib_rs, hk_def_off, None, 0)
        .unwrap();
    assert!(
        hk_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("if let HandleKind::Current")),
        "if let HandleKind::Current must not be skipped as local let binding: {:?}",
        hk_refs.hits
    );
    assert!(
        hk_refs.hits.iter().any(|h| h.snippet.contains("HK::Multi")),
        "function-local `use HandleKind as HK` alias must be found in refs: {:?}",
        hk_refs.hits
    );

    // 6. AST-based irrefutable pattern checks in `fill_match_arms`:
    let refut_off = byte_of_sub(
        lib_src,
        "pub fn match_refutable_payload(e: AstPatEnum) -> u32 {\n    match e",
        "match e",
    );
    let refut_actions = eng.structural_code_actions_at_offset(&lib_rs, refut_off, None, None);
    let fill_act = refut_actions
        .iter()
        .find(|a| a.title == "Fill match arms")
        .expect(
            "refutable Wrap(Some(v)) and Struct { opt: Some(x), .. } must offer Fill match arms",
        );
    let inserted: String = fill_act.edits.iter().map(|e| e.new_text.as_str()).collect();
    assert!(
        inserted.contains("AstPatEnum::Wrap") && inserted.contains("AstPatEnum::Struct"),
        "missing refutably-matched Wrap and Struct variants: {inserted:?}"
    );
    assert!(
        !inserted.contains("AstPatEnum::Unit") && !inserted.contains("AstPatEnum::Pair"),
        "irrefutably-covered Unit and Pair (with @ & comment) must NOT be re-added: {inserted:?}"
    );

    let irref_off = byte_of_sub(
        lib_src,
        "pub fn match_irrefutable_all(e: AstPatEnum) -> u32 {\n    match e",
        "match e",
    );
    let irref_actions = eng.structural_code_actions_at_offset(&lib_rs, irref_off, None, None);
    assert!(
        !irref_actions.iter().any(|a| a.title == "Fill match arms"),
        "fully irrefutably-covered match must NOT offer Fill match arms: {irref_actions:?}"
    );

    // 7. Lifetime-universal `impl<'de> MyVariantAccess<'de> for MyUnitVariant` is accepted,
    //    whereas lifetime-carrying Self `impl<'a> MyBorrowedBound for MyBorrowedVal<'a>` is refused.
    let enum_impl_off = byte_of_sub(
        lib_src,
        "impl<'de> MyEnumAccess<'de> for MyEnumDe<'de> {}",
        "MyEnumAccess",
    );
    let enum_actions = eng.structural_code_actions_at_offset(&lib_rs, enum_impl_off, None, None);
    let imm_act = enum_actions
        .iter()
        .find(|a| a.title == "Implement missing members")
        .expect("lifetime-universal UnitVariant impl must allow Implement missing members");
    let imm_text: String = imm_act.edits.iter().map(|e| e.new_text.as_str()).collect();
    assert!(
        imm_text.contains("type Variant = MyUnitVariant;"),
        "expected `type Variant = MyUnitVariant;` in generated impl: {imm_text:?}"
    );

    let borrowed_impl_off = byte_of_sub(
        lib_src,
        "impl MyNeedsBorrowed for MyOwnerNoLt {}",
        "MyNeedsBorrowed",
    );
    let borrowed_actions =
        eng.structural_code_actions_at_offset(&lib_rs, borrowed_impl_off, None, None);
    assert!(
        !borrowed_actions
            .iter()
            .any(|a| a.title == "Implement missing members"),
        "lifetime-carrying Self impl must NOT be blindly substituted into lifetime-free impl: {borrowed_actions:?}"
    );
}
