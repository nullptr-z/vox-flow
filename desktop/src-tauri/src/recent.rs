//! Session-local recent proper-name memory.
//!
//! Only exact surface forms that already exist in the active hotword glossary
//! may enter. The list is bounded and ordered most-recent-first; older entries
//! lose ranking weight as newer terms arrive and fall out at capacity.
//! It is deliberately not persisted: a new app session starts clean.

use std::collections::VecDeque;

use crate::correct::Glossary;

/// Maximum number of recent proper names retained for ranking.
pub const CAPACITY: usize = 16;

#[derive(Debug, Default)]
pub struct RecentTerms {
    terms: VecDeque<String>,
}

impl RecentTerms {
    pub fn clear(&mut self) {
        self.terms.clear();
    }

    /// Observe exact, known lexicon terms in raw ASR text. Longer matches are
    /// preferred, and two-character common words are ignored to keep the
    /// memory focused on proper names.
    pub fn observe_text(&mut self, glossary: &Glossary, raw_text: &str) {
        if glossary.is_empty() || raw_text.is_empty() {
            return;
        }
        for term in glossary.exact_matches_in(raw_text) {
            if term.chars().count() >= 3 {
                self.observe(term);
            }
        }
    }

    fn observe(&mut self, term: String) {
        if let Some(pos) = self.terms.iter().position(|t| *t == term) {
            self.terms.remove(pos);
        }
        self.terms.push_front(term);
        while self.terms.len() > CAPACITY {
            self.terms.pop_back();
        }
    }

    /// Most-recent-first snapshot used as ranking evidence.
    pub fn snapshot(&self) -> Vec<String> {
        self.terms.iter().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn glossary() -> Glossary {
        Glossary::new_mixed(
            ["阿尔萨斯", "吉安娜", "瓦丝琪", "纳克萨玛斯"],
            Vec::<String>::new(),
        )
    }

    #[test]
    fn learns_only_exact_lexicon_terms() {
        let g = glossary();
        let mut recent = RecentTerms::default();
        recent.observe_text(&g, "阿尔萨斯和吉安娜在集合");
        assert_eq!(recent.snapshot(), vec!["吉安娜", "阿尔萨斯"]);

        // A one-character ASR typo is not trusted memory.
        recent.observe_text(&g, "阿尔萨丝来了");
        assert_eq!(recent.snapshot(), vec!["吉安娜", "阿尔萨斯"]);
    }

    #[test]
    fn refreshes_and_evicts_oldest() {
        let g = glossary();
        let mut recent = RecentTerms::default();
        recent.observe_text(&g, "阿尔萨斯");
        recent.observe_text(&g, "瓦丝琪");
        recent.observe_text(&g, "阿尔萨斯");
        assert_eq!(recent.snapshot(), vec!["阿尔萨斯", "瓦丝琪"]);

        for i in 0..CAPACITY + 2 {
            recent.observe(format!("测试词{i}"));
        }
        assert_eq!(recent.snapshot().len(), CAPACITY);
        assert!(!recent.snapshot().contains(&"测试词0".to_string()));
    }

    #[test]
    fn clear_removes_all() {
        let g = glossary();
        let mut recent = RecentTerms::default();
        recent.observe_text(&g, "阿尔萨斯");
        recent.clear();
        assert!(recent.snapshot().is_empty());
    }
}
