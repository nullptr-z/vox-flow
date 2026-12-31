use super::*;

const WOW_TERMS: &[&str] = &["霜之哀伤", "灰烬使者", "纳斯利亚堡", "埃辛诺斯战刃"];

fn wow_glossary() -> Glossary {
    Glossary::new(WOW_TERMS)
}

fn fix(s: &str) -> String {
    correct_zh(s, true, None)
}

#[test]
fn fixes_exact_homophone_typos() {
    assert_eq!(fix("我们因该在次确认一下"), "我们应该再次确认一下");
    assert_eq!(fix("以经按装好了"), "已经安装好了");
    assert_eq!(fix("时侯不早了"), "时候不早了");
    assert_eq!(fix("这是一个好象的测试"), "这是一个好像的测试");
    assert_eq!(fix("这是什幺玩意儿"), "这是什么玩意儿");
}

#[test]
fn leaves_correct_and_plain_text_untouched() {
    // Token boundaries keep legitimate substrings such as 在次 / 以经 intact.
    assert_eq!(fix("现在次要问题先放一放"), "现在次要问题先放一放");
    assert_eq!(fix("你可以经过这里"), "你可以经过这里");
    assert_eq!(fix("这个原因该怎么说"), "这个原因该怎么说");

    let g = wow_glossary();
    for s in [
        "今天天气不错，我们去公园散步吧。",
        "Hello, this is a mixed 中英 sentence.",
        "",
        "霜之哀伤和灰烬使者",
    ] {
        assert_eq!(correct_zh(s, true, Some(&g)), s);
    }
}

#[test]
fn fixes_glossary_by_pinyin() {
    let g = wow_glossary();
    assert_eq!(
        correct_zh("我拿到双之哀伤了", false, Some(&g)),
        "我拿到霜之哀伤了"
    );
    assert_eq!(correct_zh("灰尽使者很强", false, Some(&g)), "灰烬使者很强");
    assert_eq!(
        correct_zh("这个灰尽使着不错", false, Some(&g)),
        "这个灰烬使者不错"
    );
    assert_eq!(
        correct_zh("去纳斯利亚宝打本", false, Some(&g)),
        "去纳斯利亚堡打本"
    );
}

#[test]
fn exact_short_glossary_terms_are_protected_from_model_edits() {
    let g = Glossary::new(["巫妖王", "萨尔", "火焰冲击"]);
    let text = "巫妖王让萨尔施放火焰冲击";
    let flags = g.protected_chars(text);
    // 巫妖王 (0..3), 萨尔 (4..6), 火焰冲击 (8..12) are protected;
    // the surrounding verbs are ordinary text and remain model-eligible.
    assert!(flags[0..3].iter().all(|&f| f), "巫妖王 unprotected");
    assert!(flags[4..6].iter().all(|&f| f), "萨尔 unprotected");
    assert!(flags[8..12].iter().all(|&f| f), "火焰冲击 unprotected");
    // Exact terms are protection-only; they must not trigger fuzzy rewrites.
    assert_eq!(correct_zh(text, false, Some(&g)), text);
}

#[test]
fn recent_terms_rank_but_do_not_create_matches() {
    let g = Glossary::new_mixed(Vec::<String>::new(), ["阿尔萨斯"]);
    assert_eq!(correct_zh("阿尔萨丝", false, Some(&g)), "阿尔萨斯");
    let g_both = Glossary::new_mixed(Vec::<String>::new(), ["阿尔洒丝", "阿尔萨斯"]);
    assert_eq!(correct_zh("阿尔萨丝", false, Some(&g_both)), "阿尔洒丝");
    let recent = vec!["阿尔萨斯".to_string()];
    assert_eq!(
        correct_zh_with_recent("阿尔萨丝", false, Some(&g_both), &recent),
        "阿尔萨斯"
    );
    // A recent word unknown to the glossary cannot introduce a correction.
    let unknown = vec!["阿尔萨斯".to_string()];
    let g_empty = Glossary::new(Vec::<String>::new());
    assert_eq!(
        correct_zh_with_recent("阿尔萨丝", false, Some(&g_empty), &unknown),
        "阿尔萨丝"
    );
}

#[test]
fn longer_typos_may_start_at_a_protected_term_boundary() {
    let g = Glossary::new_mixed(
        [
            "奥术",
            "火焰",
            "纳克",
            "祖阿曼",
            "祖阿曼德",
            "奥术冲击",
            "火焰冲击",
            "纳克萨玛斯",
        ],
        Vec::<String>::new(),
    );
    assert_eq!(
        correct_zh("他读条奥术冲机", false, Some(&g)),
        "他读条奥术冲击"
    );
    assert_eq!(
        correct_zh("小德用火焰宠击", false, Some(&g)),
        "小德用火焰冲击"
    );
    assert_eq!(
        correct_zh("我们打纳克萨麻斯", false, Some(&g)),
        "我们打纳克萨玛斯"
    );
    // Correct long terms and normal term + particle stay untouched.
    assert_eq!(
        correct_zh("他释放奥术冲击", false, Some(&g)),
        "他释放奥术冲击"
    );
    assert_eq!(
        correct_zh("请确认祖阿曼的进度", false, Some(&g)),
        "请确认祖阿曼的进度"
    );
}

#[test]
fn normalizes_spoken_digits_inside_ascii_identifiers() {
    assert_eq!(fix("我们用 k八s 部署服务"), "我们用 k8s 部署服务");
    assert_eq!(fix("他说八岁了"), "他说八岁了");
    assert_eq!(fix("一个八岁的孩子"), "一个八岁的孩子");
}

#[test]
fn glossary_only_when_typo_fixes_off() {
    let g = wow_glossary();
    assert_eq!(
        correct_zh("我拿到双之哀伤了", false, Some(&g)),
        "我拿到霜之哀伤了"
    );
    // Typo rules stay disabled.
    assert_eq!(
        correct_zh("我们因该出发了", false, Some(&g)),
        "我们因该出发了"
    );
    // No glossary and no typo fixes: untouched.
    assert_eq!(correct_zh("因该在次确认", false, None), "因该在次确认");
}

#[test]
fn near_pinyin_three_char_for_custom_and_common_pack_terms() {
    let g = Glossary::new_mixed(["拍卖行", "实验室"], Vec::<String>::new());
    // 卖 (mai4) → 面 (mian4): same initial and tone, two letter edits.
    assert_eq!(correct_zh("去排面行看看", false, Some(&g)), "去拍卖行看看");
    // Pure homophone collisions must not trigger for pack 3-char terms:
    // 实验时 / 使用时 share pinyin with 实验室 but are normal phrases.
    assert_eq!(correct_zh("实验时很小心", false, Some(&g)), "实验时很小心");
    assert_eq!(
        correct_zh("使用时注意安全", false, Some(&g)),
        "使用时注意安全"
    );
    // Custom 3-char words additionally accept a single homophone slip.
    let custom = Glossary::new_mixed(Vec::<String>::new(), ["巫妖王"]);
    assert_eq!(correct_zh("乌妖王来了", false, Some(&custom)), "巫妖王来了");
}

#[test]
fn candidate_pipeline_preserves_source_text() {
    let text = "我们因该在次确认一下";
    let candidates = propose_corrections(text, true, None, &[]);
    assert_eq!(text, "我们因该在次确认一下");
    assert!(candidates
        .iter()
        .any(|c| c.source == CandidateSource::ExactTypo && c.replacement == "应该"));
    let selected = conservative_corrections(text, candidates);
    assert_eq!(
        apply_candidate_edits(text, &selected),
        "我们应该再次确认一下"
    );
    assert_eq!(text, "我们因该在次确认一下");
}

#[test]
fn correction_trace_records_candidates_and_selected_edits() {
    let text = "我拿到双之哀伤了";
    let glossary = Glossary::new_mixed(["霜之哀伤"], Vec::<String>::new());
    let trace =
        correct_with_model_traced(text, text, false, Some(&glossary), &[], None, None).unwrap();
    assert_eq!(trace.corrected_text, "我拿到霜之哀伤了");
    assert_eq!(trace.asr_text, text);
    assert_eq!(trace.source_text, text);
    assert_eq!(trace.groups.len(), 1);
    let group = &trace.groups[0];
    assert_eq!(group.original, "双之哀伤");
    assert_eq!(group.selected.as_deref(), Some("霜之哀伤"));
    assert!(group
        .candidates
        .iter()
        .any(|c| c.text == "霜之哀伤" && c.source == "hotword" && c.selected));

    let untouched =
        correct_with_model_traced("今天天气不错", "今天天气不错", false, None, &[], None, None)
            .unwrap();
    assert!(untouched.groups.is_empty());
    assert_eq!(untouched.corrected_text, untouched.source_text);

    // A proposed but rejected candidate stays visible without being marked
    // as the selected edit.
    let rejected_glossary = Glossary::new_mixed(["先驱者"], Vec::<String>::new());
    let rejected = correct_with_model_traced(
        "我们需要先击败先驱浙",
        "我们需要先击败先驱浙",
        false,
        Some(&rejected_glossary),
        &[],
        None,
        None,
    )
    .unwrap();
    assert_eq!(rejected.corrected_text, "我们需要先击败先驱浙");
    let group = rejected
        .groups
        .iter()
        .find(|g| g.candidates.iter().any(|c| c.text == "先驱者"))
        .expect("glossary candidate should be visible");
    assert!(group.selected.is_none());
    assert!(group.candidates.iter().all(|c| !c.selected));
}

#[test]
fn review_decision_uses_display_coordinates_after_length_changing_edits() {
    let auto = CorrectionCandidate::new(
        0,
        2,
        "甲乙",
        "甲乙丙".to_string(),
        CandidateSource::Glossary,
        10,
        Some(MatchKind::Strict),
        true,
    );
    let review = CorrectionCandidate::new(
        2,
        4,
        "丙丁",
        "丙丁丁".to_string(),
        CandidateSource::Model,
        0,
        None,
        true,
    );
    let selection = CandidateSelection {
        corrected_text: "甲乙丙丙丁".to_string(),
        candidates: vec![auto.clone(), review],
        selected: vec![auto],
        review_spans: vec![(2, 4)],
        recall_drops: Vec::new(),
        lifecycle: Vec::new(),
    };
    let trace = CorrectionTrace::from_selection("甲乙丙丁", "甲乙丙丁", selection);
    assert!(trace.needs_review());
    let decision = trace
        .decisions
        .iter()
        .find(|d| d.decision == DecisionKind::NeedsReview)
        .expect("review decision should be present");
    assert_eq!(decision.original, "丙丁");
    assert_eq!((decision.display_start, decision.display_end), (3, 5));
    let display_chars: Vec<char> = trace.corrected_text.chars().collect();
    let retained: String = display_chars[decision.display_start..decision.display_end]
        .iter()
        .collect();
    assert_eq!(retained, "丙丁");
}

#[test]
fn no_model_fallback_uses_only_conservative_glossary_candidates() {
    let g = Glossary::new_mixed(["先驱者", "霜之哀伤"], Vec::<String>::new());
    let strict = propose_corrections("我拿到双之哀伤了", false, Some(&g), &[]);
    assert!(strict
        .iter()
        .any(|c| c.replacement == "霜之哀伤" && c.exact_pinyin));
    let selected = conservative_corrections("我拿到双之哀伤了", strict);
    assert_eq!(
        apply_candidate_edits("我拿到双之哀伤了", &selected),
        "我拿到霜之哀伤了"
    );

    let relaxed = propose_corrections("我们需要先击败先驱浙", false, Some(&g), &[]);
    assert!(relaxed
        .iter()
        .any(|c| { c.replacement == "先驱者" && c.kind == Some(MatchKind::CommonRelaxed) }));
    assert!(conservative_corrections("我们需要先击败先驱浙", relaxed).is_empty());
}

#[test]
fn overlap_resolution_picks_best_global_set() {
    let low = CorrectionCandidate::new(
        0,
        2,
        "甲乙",
        "甲".to_string(),
        CandidateSource::Glossary,
        10,
        Some(MatchKind::Strict),
        true,
    );
    let high = CorrectionCandidate::new(
        1,
        3,
        "乙丙",
        "乙".to_string(),
        CandidateSource::Glossary,
        20,
        Some(MatchKind::Strict),
        true,
    );
    let selected = resolve_candidate_overlaps(3, vec![low, high], |c| Some(c.prior_score as f64));
    assert_eq!(selected.len(), 1);
    assert_eq!(selected[0].replacement, "乙");
}

#[test]
fn relaxed_matching_skips_known_dictionary_words() {
    let g = Glossary::new_mixed(Vec::<String>::new(), ["拍卖行"]);
    // 三件套 is a known word and must never be rewritten under any rule.
    assert_eq!(
        correct_zh("买了两套三件套", false, Some(&g)),
        "买了两套三件套"
    );
}
