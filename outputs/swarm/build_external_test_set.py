"""Build the curated, audited, anti-leakage external_test_set.csv from collector outputs."""

from __future__ import annotations

import csv
import pandas as pd

from curate_and_label import (
    EXTERNAL_TEST_CSV,
    REQUIRED_COLUMNS,
    TIKTOK_CANDIDATES_CSV,
    X_CANDIDATES_CSV,
    load_gold_leakage_sets,
    validate_external_test_set,
)


def _snippet(text: str, limit: int = 42) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= limit else clean[: limit - 3] + "..."


# Curated selections from x_candidates.csv (by row index in x_candidates.csv)
# Tuple: (gold_label, notes, label_reason)
X_SELECTIONS: dict[int, tuple[int, str, str]] = {
    # --- judol_obfuscated (14) ---
    4: (1, "judol_obfuscated", "Promotes DEWA234 20% weekend deposit bonus using bold Unicode font and heylink join URL."),
    5: (1, "judol_obfuscated", "Promotes DEWA234 with fake WD payout claim, Gates of Olympus pattern, and Telegram testi link."),
    6: (1, "judol_obfuscated", "Promotes DEWA234 with fake WD guarantee, Wild Bandito pattern, and heylink join URL."),
    7: (1, "judol_obfuscated", "Promotes DEWA234 weekend deposit bonus using mathematical bold Unicode text and join URL."),
    8: (1, "judol_obfuscated", "Promotes SLOTSCATTER99 RTP gacor link using mathematical bold Unicode obfuscation."),
    9: (1, "judol_obfuscated", "Promotes SLOTSCATTER99 RTP URL with mathematical bold Unicode text and slot hashtags."),
    13: (1, "judol_obfuscated", "Promotes DEWA234 registration link using mathematical bold Unicode obfuscation."),
    14: (1, "judol_obfuscated", "Promotes DEWA234 slot login URL using mathematical bold Unicode obfuscation."),
    24: (1, "judol_obfuscated", "Promotes DEWA234 20% deposit bonus using mathematical bold Unicode text and join link."),
    25: (1, "judol_obfuscated", "Promotes DEWA234 with fake WD claim, Super Golf Drive pattern, and Telegram testi link."),
    89: (1, "judol_obfuscated", "Promotes DEWA234 with bold Unicode 'dijamin gacor dan maxwin' and heylink login URL."),
    90: (1, "judol_obfuscated", "Promotes DEWA234 with bold Unicode promo text and Google search instruction."),
    91: (1, "judol_obfuscated", "Promotes SLOT633 gambling login URL (selote633.app) using mathematical bold Unicode font."),
    92: (1, "judol_obfuscated", "Promotes SLOT633 alternative login URL (selote633.info) using mathematical bold Unicode font."),
}

# --- X: judol_plain (58 = 42 original + 16 diverse new brands) ---
_X_PLAIN_REASONS: dict[int, str] = {
    0: "Promotes KEDAI168 slot gacor YouTube Short with #situsslotgacor and #kedai168login.",
    1: "Promotes KEDAI168 slot gacor with 98% RTP claim and scatter video link.",
    2: "Promotes KEDAI168 slot gacor pattern and #situsgacor / #slottogel hashtags.",
    3: "Promotes KEDAI168 Medium post promising slot gacor profit and maxwin.",
    10: "Promotes slot gacor agency with RTP maxwin claim and bit.ly link.",
    11: "Promotes trusted online slot site with pola gacor and bit.ly registration link.",
    12: "Promotes slot agency with fast 1-3 minute WD claim, 20% new member bonus, and bit.ly URL.",
    15: "Promotes SUPERFUN99 jackpot and 100% new member bonus with heylink URL.",
    16: "Promotes SUPERFUN99 registration for millions-rupiah jackpot and 100% deposit bonus.",
    17: "Promotes JAGUAR33 gacor slot link via bit.ly registration URL.",
    18: "Promotes JAGUAR33 PG Soft Battleground Royale slot with bit.ly registration link.",
    19: "Promotes JAGUAR33 Destiny Sun & Moon slot recommendation with bit.ly URL.",
    20: "Promotes JAGUAR33 as trusted slot site agent with bit.ly registration link.",
    21: "Promotes Princess 1000 slot with fake 6,328,320 jackpot claim and heylink URL.",
    22: "Promotes Gates of Olympus slot with fake 2,000,000 maxwin claim and promo link.",
    23: "Promotes KEDAI168 slot gacor video with #situslotgacor and #maxwinslotonline.",
    26: "Promotes 2025 trusted slot gacor site with 98% RTP, fast withdraw, and short-gg link.",
    27: "Promotes viral 2025 slot online site with 98% RTP, fast deposit, and short-gg link.",
    28: "Promotes slot online site with 98% RTP and auto-win new member promo via short-gg link.",
    29: "Promotes slot gacor site with 98% RTP, fast WD, and short-gg registration link.",
    30: "Posts fake Starlight Princess win testimonial for @rawontoto with link gacor.",
    31: "Posts fake Gates of Olympus 1000 win testimonial with t.ly link gacor.",
    32: "Posts fake Mahjong Ways win testimonial for @rawontoto with t.ly link gacor.",
    33: "Posts fake Sweet Bonanza 1000 win testimonial with t.ly link gacor.",
    34: "Offers slot gacor info from admin with #slotgacor and #judislot hashtags.",
    35: "Promotes slot welcome bonus claim via cutt.ly/gacormasss88 link.",
    36: "Promotes trusted judi slot gacor link via cutt.ly/gacormasss88.",
    37: "Invites users to slot gacor and judi bola link in bio with #w88.",
    38: "Promotes Kedai168cuan via Google search with 25RB capital and 99% RTP claim.",
    39: "Promotes Kedai168 as best slot gacor site with #slottogel and #slotmaxwin.",
    40: "Runs @slotgacorkd giveaway asking followers to reply 'GACOR' + WD screenshot.",
    41: "Posts fake 5,940,000 Mahjongways free-spin win testimonial promoting slot play.",
    42: "Promotes DEWA234 jackpot slot pattern with Mahjong Ways 2 bet steps and heylink URL.",
    43: "Promotes Pragmatic Play & PG Soft scatter-hunting gambling event.",
    44: "Invites users to play slots on DEWA234 with heylink join URL and Telegram testi.",
    45: "Promotes DEWA234 Lucky Neko & Treasures of Aztec slot patterns with join URL.",
    46: "Promotes SLOTSCATTER99 loss-guarantee gambling bonus with mez.ink registration URL.",
    47: "Promotes trusted slot gacor link with banjir JP claim and bit.ly URL.",
    48: "Promotes slot gacor site with 1-3 min deposit/WD claim and bit.ly link.",
    49: "Promotes best slot gacor site with 100% trusted link via bit.ly.",
    50: "Promotes slot gacor and link gacor with bit.ly registration URL.",
    51: "Promotes best 2024 slot gacor info with bit.ly registration link.",
    # 16 diverse new X judol_plain candidates (indices 141..162)
    141: "Promotes DensusTotoVIP Toto Macau 5D prediction with #bandartotomacau and #densustogel.",
    142: "Promotes DensusTotoVIP Tuesday Toto Macau 5D prediction with #densustoto.",
    144: "Promotes Aslibandar89 toto slot & togel site with 100% cashback and bio.site link.",
    145: "Posts GTATOGEL fake Rp50M Hongkong togel withdraw proof for masked user ID.",
    146: "Posts GTATOGEL fake Rp20M Gates of Olympus jackpot withdraw proof.",
    148: "Promotes Gorilla4D online toto and slot entertainment with #gorilla4d and #olympus.",
    149: "Posts Toto Macau betting number predictions across multiple draw hours.",
    151: "Promotes FUJIPLAY88 Thailand-server slot site with cutt.ly/gacormasss88 link.",
    152: "Invites users to play slot games on JAGUAR33 via bit.ly/m/JAGUAR33NEW.",
    153: "Promotes JAGUAR33 PG slot Spirited Wonder with 10x win claim and bit.ly link.",
    155: "Posts SITUS303 fake 12JT withdraw win announcement for masked user PRA**1.",
    157: "Promotes SITUS303 freespin and freebet gambling event.",
    158: "Promotes Jamin Maxwin slot tips and RTP cheat via wlo.link/@jaminmaxwin.",
    159: "Promotes mesa168 slot site with 98% win rate and Olympus/Inces maxwin claims.",
    160: "Promotes Mesa168 slot gacor claiming 25rb capital to 3jt maxwin with heylink URL.",
    162: "Promotes slot gacor modal receh and #situsmudahmenang maxwin invitation.",
}
for idx, reason in _X_PLAIN_REASONS.items():
    X_SELECTIONS[idx] = (1, "judol_plain", reason)

# --- X: hard_negative_anti_judol (9) ---
for idx, reason in [
    (53, "Anti-judol campaign advising families not to open gambling links (#StopJudiOnline)."),
    (54, "Anti-judol awareness post warning that online gambling ruins work focus (#StopJudiOnline)."),
    (55, "Anti-judol awareness post warning youth against instant-profit traps (#BerantasJudiOnline)."),
    (56, "Anti-judol post warning that online gambling drains time and money (#StopJudiOnline)."),
    (57, "Political thread alleging involvement in an online gambling mafia without promoting sites."),
    (58, "Polri public notice reporting government blocking of 849,067 online gambling contents."),
    (59, "News report on Police Chief Listyo Sigit announcing arrest of gambling boss Apin BK."),
    (60, "Investigative thread exposing alleged online gambling syndicate figure at Komdigi."),
    (61, "Investigative thread criticising alleged Komdigi insider involved in online gambling."),
]:
    X_SELECTIONS[idx] = (0, "hard_negative_anti_judol", reason)

# --- X: hard_negative_slang (11) ---
for idx, reason in [
    (63, "News report on a Gran Max car accident at Queen City Mall Semarang."),
    (64, "Football news about Barcelona players receiving iPhone 18 Pro Max Gold gifts."),
    (65, "Football reply saying 'Menang kalah itu biasa' while criticizing VAR."),
    (66, "Playful Persib football reply joking about winning ('menang terus') without gambling."),
    (67, "DANA x MPL ID gaming promo using 'Top up lagi, main lagi, menang lagi' for esports."),
    (70, "BRI Super League football news on Persita Tangerang winning against Persijap Jepara."),
    (71, "UCL football report on Real Madrid winning at Emirates Stadium."),
    (72, "Football commentary noting no EPL team won ('menang') in UCL this week."),
    (73, "Football news on Persib Bandung losing 3-0 and hoping to win ('menang') next match."),
    (75, "Football news about Dewa United winning against Persebaya Surabaya."),
    (77, "Football report on Barcelona winning 2-1 over Manchester City."),
]:
    X_SELECTIONS[idx] = (0, "hard_negative_slang", reason)

# --- X: hard_negative_entity_or_font (9) ---
for idx, reason in [
    (78, "Official Timnas Indonesia full-time match update using bold serif Unicode font."),
    (79, "Official Timnas Indonesia post highlighting Sheva Imut with bold Unicode 'EKSKLUSIF'."),
    (80, "Official Timnas Indonesia half-time score update (0 vs 0) using bold Unicode font."),
    (81, "Official PSSI announcement on FIFA Financial Governance Workshop using italic Unicode."),
    (82, "Official PSSI post on FIFA Football Governance Conference using bold/italic Unicode."),
    (83, "Official PSSI Congress announcement using bold Unicode font for 'PSSI'."),
    (84, "Official PSSI Coach Educator tribute using italic Unicode font."),
    (86, "Official PSSI & FIFA women's coaching post using bold sans-serif Unicode font."),
    (87, "Official PSSI National Teacher's Day greeting using bold serif Unicode font."),
]:
    X_SELECTIONS[idx] = (0, "hard_negative_entity_or_font", reason)

# --- X: normal (34) ---
_X_NORMAL_INDICES = [
    93, 94, 95, 96, 97, 98, 99, 100, 101, 102,
    103, 104, 105, 106, 107, 108, 109, 110, 111, 112,
    113, 114, 115, 116, 117, 118, 119, 120, 121, 122,
    131, 132, 134, 135,
]

# Curated selections from tiktok_candidates.csv (by row index in tiktok_candidates.csv)
TIKTOK_SELECTIONS: dict[int, tuple[int, str, str]] = {
    # --- judol_obfuscated (7) ---
    0: (1, "judol_obfuscated", "Fake 37JT withdraw brag ('WD 37JT REZEKI HARI INI') in bold italic Unicode font."),
    1: (1, "judol_obfuscated", "Promotes @Tujajp gambling handle disguised with Thai math spam and Zalgo text."),
    2: (1, "judol_obfuscated", "Promotes @TUJAJP with decorative brackets, bold Unicode, and Thai math spam."),
    3: (1, "judol_obfuscated", "Promotes @TUJAJP gambling handle masked with emoji chains and Thai calculus spam."),
    4: (1, "judol_obfuscated", "Promotes @TUJAJP gambling handle with 'untung lagi' disguised by math/Zalgo noise."),
    5: (1, "judol_obfuscated", "Promotes @𝗧𝗨𝗝𝗔𝗝𝗣 ('The power of Mahjong', 'cari aja di google') with Zalgo/Thai obfuscation."),
    6: (1, "judol_obfuscated", "Promotes @𝗧𝗨𝗝𝗔𝗝𝗣 ('CARI DI GOOGLE MASSSE') with bold Unicode, Zalgo, and math spam."),
    # --- judol_plain (1) ---
    7: (1, "judol_plain", "Promotes MAWARTOTO gambling site with small-capital big-JP invitation."),
}

# --- TikTok: hard_negative_anti_judol (12) ---
for idx, reason in [
    (10, "Critiques suspected rogue officers protecting online gambling ('Judol') syndicates."),
    (15, "Advocates eradicating online gambling ('judol harus diberantas') to protect youth."),
    (16, "Comments on alleged online gambling ('sarang judol') locations in East Jakarta and Bogor."),
    (17, "Expresses outrage over alleged online gambling headquarters ('markas judol')."),
    (18, "Questions why online gambling sites ('situs judol') remain unblocked."),
    (19, "Calls for Indonesia to be clean from gambling ('Brantas judol!')."),
    (20, "Asks why online gambling is hard to eradicate given its many victims."),
    (21, "Hopes online gambling ('judi onlen') is soon eradicated for ruining youth."),
    (22, "Criticizes weak blocking of obfuscated gambling sites ('Jud0I' / 'judhoI')."),
    (24, "Prays that online gambling ('judi onglen') is quickly eliminated by the government."),
    (25, "Demands strict law enforcement against online gambling ('judi online merusak rakyat')."),
    (26, "Demands eradicating online gambling masterminds to the roots."),
]:
    TIKTOK_SELECTIONS[idx] = (0, "hard_negative_anti_judol", reason)

# --- TikTok: hard_negative_slang (12) ---
for idx, reason in [
    (28, "Football comment praising player Gabi as 'gacor' and inviting him to Bandung."),
    (29, "Esports comment praising player Savero as 'gacor parah'."),
    (30, "Esports comment noting player Ress transferred to Dewa United."),
    (31, "Esports comment saying 'hoki' about match against NAVI."),
    (32, "Esports comment praising Savero's gameplay as 'gacor parah'."),
    (35, "Football comment praising 'gacorrr menanggg'."),
    (36, "Football comment praising Thailand's keeper, defender, and striker as 'gacor'."),
    (37, "Football comment calling a match win lucky ('Menang hoki bukan jago')."),
    (38, "Football comment praising a player's assist as 'Gacorrrr'."),
    (40, "Football comment praising Egy's assist as 'gacor banget'."),
    (51, "Stock market comment praising healthy market and retail profit ('ritel cuan')."),
    (52, "Stock market comment hoping IHSG rises and gives profit ('ngasih cuan')."),
]:
    TIKTOK_SELECTIONS[idx] = (0, "hard_negative_slang", reason)

# --- TikTok: hard_negative_entity_or_font (7) ---
for idx, reason in [
    (56, "User mention using monospace Unicode font (@alyakankiutt) without gambling."),
    (61, "Normal Indonesian comment 'sebelum ribuan' written in monospace Unicode font."),
    (62, "Normal Indonesian comment asking about song title in monospace Unicode font."),
    (63, "Fan comment about Uti and Abang Rakin written in bold serif Unicode font."),
    (65, "Political/social comment 'ERA MBG APAPUN TERCAPAI BROO' in bold italic Unicode font."),
    (66, "Football comment asking about Marselino jersey in double-struck/fraktur Unicode font."),
    (67, "Football comment 'Juara mah bebas' written in sans-serif italic Unicode font."),
]:
    TIKTOK_SELECTIONS[idx] = (0, "hard_negative_entity_or_font", reason)

# --- TikTok: normal (66) ---
_TIKTOK_NORMAL_INDICES = [
    68, 69, 70, 71, 72, 73, 74, 75, 76, 77,
    79, 80, 81, 82, 83, 84, 85, 86, 87, 88,
    89, 90, 91, 92, 93, 94, 95, 96, 97, 98,
    99, 100, 101, 102, 103, 104, 105, 106, 107, 108,
    109, 110, 112, 113, 114, 115, 116, 117, 118, 119,
    120, 121, 122, 123, 124, 125, 126, 128, 129, 130,
    131, 132, 133, 134, 135, 136,
]


def build() -> None:
    x_df = pd.read_csv(X_CANDIDATES_CSV, encoding="utf-8-sig", keep_default_na=False)
    t_df = pd.read_csv(TIKTOK_CANDIDATES_CSV, encoding="utf-8-sig", keep_default_na=False)

    gold_exact, _ = load_gold_leakage_sets()
    rows: list[dict[str, object]] = []
    seen_raw: set[str] = set()

    # Populate normal selections with row-specific snippet reasons
    x_spec = dict(X_SELECTIONS)
    for idx in _X_NORMAL_INDICES:
        snip = _snippet(str(x_df.iloc[idx]["raw_text"]))
        x_spec[idx] = (0, "normal", f"Organic Indonesian X post/reply ('{snip}') with no gambling promotion.")

    t_spec = dict(TIKTOK_SELECTIONS)
    for idx in _TIKTOK_NORMAL_INDICES:
        snip = _snippet(str(t_df.iloc[idx]["raw_text"]))
        t_spec[idx] = (0, "normal", f"Organic Indonesian TikTok comment ('{snip}') with no gambling promotion.")

    for seq_num, idx in enumerate(sorted(x_spec.keys()), start=1):
        src = x_df.iloc[idx]
        raw_text = str(src["raw_text"])
        assert raw_text.strip() != "", f"Empty X raw_text at {idx}"
        assert raw_text not in gold_exact, f"Gold leakage at X {idx}"
        assert raw_text not in seen_raw, f"Duplicate raw_text at X {idx}"
        seen_raw.add(raw_text)
        gold_label, notes, label_reason = x_spec[idx]
        rows.append(
            {
                "comment_id": f"ext_x_{seq_num:04d}",
                "platform": "X",
                "source_url": str(src["source_url"]),
                "raw_text": raw_text,
                "gold_label": int(gold_label),
                "notes": notes,
                "label_reason": label_reason,
            }
        )

    for seq_num, idx in enumerate(sorted(t_spec.keys()), start=1):
        src = t_df.iloc[idx]
        raw_text = str(src["raw_text"])
        assert raw_text.strip() != "", f"Empty TikTok raw_text at {idx}"
        assert raw_text not in gold_exact, f"Gold leakage at TikTok {idx}"
        assert raw_text not in seen_raw, f"Duplicate raw_text at TikTok {idx}"
        seen_raw.add(raw_text)
        gold_label, notes, label_reason = t_spec[idx]
        rows.append(
            {
                "comment_id": f"ext_tiktok_{seq_num:04d}",
                "platform": "TikTok",
                "source_url": str(src["source_url"]),
                "raw_text": raw_text,
                "gold_label": int(gold_label),
                "notes": notes,
                "label_reason": label_reason,
            }
        )

    out_df = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)
    EXTERNAL_TEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(
        EXTERNAL_TEST_CSV,
        index=False,
        encoding="utf-8-sig",
        quoting=csv.QUOTE_MINIMAL,
    )

    report = validate_external_test_set()
    print("Validation report:", report)
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    build()
