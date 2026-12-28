#!/usr/bin/env python3
"""Append WoW skill/map/NPC eval sections and emit a supplemental lexicon.

Generated rows use the same A/C semantics as the base eval:
  A + raw == corrected: correct term must be preserved
  A + raw != corrected: one-character homophone ASR error must be fixed
  C + raw == correct sentence: a bad homophone rewrite must be rejected

Requires the temporary analysis venv: /tmp/vox-pinyin-venv (pypinyin + jieba).
The app lexicon is read from the downloaded wow.txt; missing terms are written
to wow_extra.tsv, which can also be used as a downloadable supplemental pack
source. Nothing is written into application source code.
"""
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import jieba
from pypinyin import Style, pinyin

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MD = REPO / "spaces" / "整句级.md"
EXTRA = HERE / "wow_extra.tsv"
LEXICON = Path.home() / "Library/Application Support/com.voxflow.desktop/models/hotwords/wow.txt"
START = "<!-- WOW_EVAL_EXTRA_START -->"
END = "<!-- WOW_EVAL_EXTRA_END -->"

SKILLS = [
    "火球术", "寒冰箭", "冰枪术", "暴风雪", "炎爆术", "奥术冲击", "奥术弹幕", "变形术",
    "闪现术", "法力护盾", "寒冰护体", "冰霜新星", "深冬之寒", "冰冷血脉", "冰川尖刺",
    "彗星风暴", "烈焰风暴", "龙息术", "火焰冲击", "寒冰屏障", "奥术强化", "时间扭曲",
    "镜像", "唤醒", "急速冷却", "冰霜之球", "寒冰宝珠", "冰风暴", "圣光术", "圣光闪现",
    "圣光道标", "审判", "奉献", "制裁之锤", "愤怒之锤", "十字军打击", "神圣风暴",
    "黎明之光", "圣洁护盾", "复仇之怒", "闪电箭", "闪电链", "熔岩爆裂", "大地震击",
    "大地震颤", "治疗波", "治疗链", "激流", "激涌", "元素冲击", "野性狼魂", "风暴打击",
    "风切", "超载", "升腾", "嗜血", "英勇", "月火术", "阳炎术", "回春术", "愈合",
    "野性成长", "星涌术", "星辰坠落", "飓风", "纠缠根须", "台风", "痛击", "撕碎",
    "斜掠", "割裂", "横扫", "狂暴", "生存本能", "惩击", "圣火术", "暗言术",
    "精神鞭笞", "心灵尖刺", "精神灼烧", "愈合祷言", "暗影箭", "腐蚀术", "痛苦无常",
    "吸取灵魂", "生命分流", "恶魔卫士", "恶魔冲锋", "灵魂石", "召唤仪式", "背刺",
    "影袭", "剔骨", "毒刃", "毁伤", "切割", "剑刃乱舞", "脚踢", "肾击", "闷棍",
    "致盲", "佯攻", "疾跑", "消失", "暗影之刃", "死亡之握", "冰霜打击", "湮灭",
    "血沸", "枯萎凋零", "反魔法护罩", "脓疮打击", "凋零缠绕", "灵魂收割", "恶魔变形",
    "恶魔尖刺", "英勇打击", "斩杀", "猛击", "盾牌猛击", "盾牌格挡", "破釜沉舟",
    "狂暴回复", "剑刃风暴", "震荡猛击", "毁灭打击", "复仇", "盾牌冲锋",
]

MAPS = [
    "艾泽拉斯", "东部王国", "卡利姆多", "诺森德", "潘达利亚", "破碎群岛", "库尔提拉斯",
    "赞达拉", "暗影界", "巨龙群岛", "暴风城", "奥格瑞玛", "铁炉堡", "达纳苏斯",
    "雷霆崖", "幽暗城", "银月城", "埃索达", "达拉然", "沙塔斯", "瓦尔莎拉",
    "苏拉玛", "阿苏纳", "至高岭", "风暴峡湾", "嚎风峡湾", "晶歌森林", "阿古斯",
    "翡翠梦境", "扎斯卡拉", "祖达萨", "沃顿", "纳兹米尔", "德鲁斯特瓦", "维克雷斯",
    "达萨罗", "伯拉勒斯", "地渊孢林", "雷文德斯", "晋升堡垒", "赎罪大厅", "赤红深渊",
    "心能大厅", "仙野", "通灵战潮", "伤逝剧场", "彼界", "塔扎维什", "纳克萨玛斯",
    "奥杜尔", "冰冠堡垒", "卡拉赞", "格鲁尔巢穴", "太阳之井", "黑暗神殿", "毒蛇神殿",
    "风暴要塞", "海加尔山", "祖阿曼", "祖尔格拉布", "奥妮克希亚", "玛拉顿", "死亡矿井",
    "黑翼之巢", "熔火之心", "安其拉", "斯坦索姆", "通灵学院", "血色修道院", "哀嚎洞穴",
    "怒焰裂谷", "诺莫瑞根", "奥达曼", "沉没神庙", "吉尔尼斯", "暮光高地", "大漩涡",
    "深岩之洲", "格瑞姆巴托", "永恒之井", "尼奥罗萨", "永恒王宫", "德拉诺", "外域",
    "荆棘谷", "艾萨拉", "费伍德森林", "冬泉谷", "希利苏斯", "安戈洛环形山",
    "东瘟疫之地", "西瘟疫之地", "辛特兰", "悲伤沼泽", "诅咒之地", "燃烧平原",
]

NPCS = [
    "阿尔萨斯", "吉安娜", "乌瑟尔", "希尔瓦娜斯", "伊利丹", "凯尔萨斯", "萨格拉斯",
    "安度因", "瓦里安", "加尔鲁什", "玛法里奥", "泰兰德", "萨尔", "格罗玛什",
    "杜隆坦", "德雷克塔尔", "古尔丹", "耐奥祖", "伊瑟拉", "阿莱克丝塔萨", "诺兹多姆",
    "卡雷苟斯", "玛里苟斯", "奈萨里奥", "奥妮克希亚", "拉格纳罗斯", "克尔苏加德",
    "辛达苟萨", "巫妖王", "奥丁", "赫娅", "沃金", "加兹鲁维", "梅卡托克", "塔兰吉",
    "莉亚德琳", "考雷斯特拉兹", "萨鲁法尔", "克罗米", "索拉查", "罗宁", "格鲁尔",
    "祖尔金", "基尔加丹", "阿克蒙德", "玛瑟里顿", "瓦丝琪", "阿纳克洛斯", "萨维斯",
    "奈法利安", "萨弗隆", "先驱者", "克洛玛古斯", "奈萨里奥", "黑龙王", "死亡之翼",
    "阿尔萨斯王", "珍娜", "普劳德摩尔", "奥格瑞姆", "古罗姆", "卡加斯", "卡德加",
    "莫德雷斯", "库尔提拉斯", "艾萨拉女王", "艾萨拉", "艾萨拉女王", "艾萨拉", "艾萨拉女王",
    "洛萨", "图拉扬", "阿达尔", "维伦", "诺布多", "穆戈尔", "图拉扬", "阿达尔",
    "维伦", "塔兰吉", "索拉查", "考雷斯特拉兹", "阿克蒙德", "基尔加丹", "萨格拉斯",
]

TEMPLATES = {
    "skill": [
        "这个{term}的冷却时间是多少",
        "请先确认{term}的施法距离",
        "团队需要有人打断{term}",
        "{term}的伤害需要统计一下",
        "这个阶段不要随便交{term}",
        "请确认{term}是否命中目标",
        "这个天赋可以强化{term}",
        "请先检查{term}的消耗",
    ],
    "map": [
        "我们先去{term}集合",
        "{term}的飞行点已经开了",
        "请确认{term}的入口位置",
        "这个任务需要前往{term}",
        "{term}的怪物等级比较高",
        "团队在{term}门口集合",
        "请检查{term}的地图标记",
        "我们从{term}坐船过去",
    ],
    "npc": [
        "{term}是这个版本的重要角色",
        "请确认{term}的任务线",
        "团队需要在{term}面前集合",
        "{term}的装备掉落需要统计",
        "这个剧情和{term}有关",
        "请检查{term}的技能说明",
        "{term}位于地图的北侧",
        "我们需要先击败{term}",
    ],
}

TITLES = {"skill": "技能名", "map": "地图名", "npc": "NPC名"}


def py(text):
    return "".join(x[0] for x in pinyin(text, style=Style.NORMAL, heteronym=False))


def homophone_map():
    """Build typo candidates from common characters only.

    A single-character jieba frequency is not enough: rare characters can have
    surprisingly high counts. Requiring the character to occur in multiple
    dictionary words filters out obscure glyphs that would never appear in a
    realistic ASR transcript.
    """
    jieba.initialize()
    freq = jieba.dt.FREQ
    word_coverage = defaultdict(int)
    for word in freq:
        if 2 <= len(word) <= 4:
            for ch in set(word):
                word_coverage[ch] += 1
    chars = [
        w
        for w in freq
        if len(w) == 1
        and "\u4e00" <= w <= "\u9fff"
        and freq.get(w, 0) >= 300
        and word_coverage.get(w, 0) >= 20
    ]
    chars.sort(key=lambda c: freq.get(c, 0), reverse=True)
    out = defaultdict(list)
    for ch in chars:
        p = py(ch)
        if p:
            out[p].append(ch)
    return out


def typo_variant(term, pos, cmap, rng):
    chars = list(term)
    p = py(chars[pos])
    candidates = [c for c in cmap.get(p, []) if c != chars[pos]]
    if not candidates:
        return None
    chars[pos] = rng.choice(candidates[:24])
    return "".join(chars)


def build_rows(terms, kind, cmap, rng):
    templates = TEMPLATES[kind]
    unique = list(dict.fromkeys(terms))
    # Two-character terms are useful for exact protection and C-class "bad
    # rewrite" cases, but the production glossary intentionally does not
    # fuzzy-correct them. A-fix rows therefore use longer terms only.
    fix_terms = [t for t in unique if len(t) >= 3]
    rows = []
    # 80 preserve + 60 fix + 20 bad-rewrite cases per category.
    for i in range(160):
        term = unique[i % len(unique)]
        template = templates[(i // len(unique) + i) % len(templates)]
        mode = "keep" if i < 80 else ("fix" if i < 140 else "bad")
        if mode == "fix":
            term = fix_terms[(i - 80) % len(fix_terms)]
        correct = template.format(term=term)
        if mode == "keep":
            rows.append((correct, correct, "A"))
            continue
        positions = list(range(len(term)))
        rng.shuffle(positions)
        variant = None
        for pos in positions:
            variant = typo_variant(term, pos, cmap, rng)
            if variant and variant != term:
                break
        if not variant:
            variant = term
        if mode == "fix":
            rows.append((template.format(term=variant), correct, "A"))
        else:
            rows.append((correct, template.format(term=variant), "C"))
    return rows


def main():
    rng = random.Random(20261228)
    cmap = homophone_map()
    all_terms = SKILLS + MAPS + NPCS
    existing = set()
    if LEXICON.is_file():
        for line in LEXICON.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                existing.add(parts[2])
    extra_terms = list(dict.fromkeys(t for t in all_terms if t not in existing))
    EXTRA.write_text(
        "".join(f"{py(t)}\t1\t{t}\n" for t in extra_terms), encoding="utf-8"
    )

    sections = []
    next_id = 321
    for kind, terms, title in (("skill", SKILLS, "技能名"), ("map", MAPS, "地图名"), ("npc", NPCS, "NPC名")):
        rows = build_rows(terms, kind, cmap, rng)
        lines = [
            f"## {8 + len(sections) + 1}. 魔兽世界{title}（160 句，ASR 修正与保护）",
            "",
            f"> 重点覆盖{title}；A 档同时包含保留与同音错字修正，C 档为坏修正回退。",
            "",
            "| #   | 原始转写 | 修正后 | 期望 |",
            "| --- | -------- | ------ | ---- |",
        ]
        for raw, corrected, expected in rows:
            lines.append(f"| {next_id} | {raw} | {corrected} | {expected} |")
            next_id += 1
        sections.append("\n".join(lines))

    block = START + "\n" + "\n\n".join(sections) + "\n" + END
    text = MD.read_text(encoding="utf-8")
    text = re.sub(re.escape(START) + r".*?" + re.escape(END), "", text, flags=re.S).rstrip()
    MD.write_text(text + "\n\n" + block + "\n", encoding="utf-8")
    print(f"wrote {next_id - 321} rows -> {MD}")
    print(f"extra terms {len(extra_terms)} -> {EXTRA}")
    print("sample extra:", extra_terms[:20])


if __name__ == "__main__":
    main()