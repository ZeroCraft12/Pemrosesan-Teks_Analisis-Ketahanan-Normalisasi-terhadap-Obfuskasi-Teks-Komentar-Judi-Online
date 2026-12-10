import csv
import importlib.util
import json
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NORM_PATH = PROJECT_ROOT / "src" / "02_normalization_pipeline.py"
MERGE_GOLD_PATH = PROJECT_ROOT / "src" / "03b_merge_label_studio_gold.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


norm = _load_module("normalization_pipeline_test", NORM_PATH)


@pytest.mark.parametrize(
    "raw_text,expected",
    [
        ("  halo\n\n\t dunia \x00  ", "halo dunia"),
        ("❤️ 𝑴0𝑵𝑨4𝑫 ❤︎", "❤️ 𝑴0𝑵𝑨4𝑫 ❤︎"),
        ("𝐷𝑂Я𝑨77   pasτi", "𝐷𝑂Я𝑨77 pasτi"),
        ("P͟͟U͟͟L͟͟A͟͟U͟͟W͟͟I͟͟N͟͟", "P͟͟U͟͟L͟͟A͟͟U͟͟W͟͟I͟͟N͟͟"),
        ("diPulau777   g4c0r", "diPulau777 g4c0r"),
        ("@user\u200b\xa0halo", "@user\u200b halo"),
        ("", ""),
        ("   \t\n  ", ""),
        (None, ""),
        (float("nan"), ""),
    ],
)
def test_normalize_raw_minimal_preserves_obfuscation(raw_text, expected):
    out = norm.normalize_raw_minimal(raw_text)
    assert out == expected
    assert norm.normalize_raw_minimal(out) == out


def test_normalize_4layer_return_contract_and_error_handling():
    res_str = norm.normalize_4layer("Pulau777 gacor")
    assert isinstance(res_str, str)
    assert res_str == "pulau777 gacor"

    meta = norm.normalize_4layer("❤️ 𝑴0𝑵𝑨4𝑫 ❤︎", profile="neural", return_meta=True)
    assert isinstance(meta, dict)
    expected_keys = {
        "normalized_text",
        "zero_width_count",
        "unicode_styled_count",
        "combining_mark_count",
        "homoglyph_count",
        "separator_split_count",
        "space_split_count",
        "camelcase_split_count",
        "leetspeak_count",
        "has_obfuscation",
        "obfuscation_types",
    }
    assert set(meta.keys()) == expected_keys

    empty_meta = norm.normalize_4layer("   ", return_meta=True)
    assert empty_meta["normalized_text"] == ""
    assert empty_meta["has_obfuscation"] is False
    assert empty_meta["obfuscation_types"] == []

    with pytest.raises(ValueError, match="Unsupported profile"):
        norm.normalize_4layer("test", profile="unknown")


def test_03b_merge_resolves_get_text_normalizer_to_02_pipeline():
    merge_mod = _load_module("merge_gold_compat_check", MERGE_GOLD_PATH)
    merge_mod._CACHED_NORMALIZER = None
    fn = merge_mod._get_text_normalizer()
    assert fn.__name__ == "normalize_4layer"
    assert merge_mod._CACHED_NORMALIZER[0] == "02"
    assert merge_mod.compute_normalized_group_key("𝑴0𝑵𝑨4𝑫") == merge_mod.compute_normalized_group_key("MONA4D")


def test_zwsp_reply_handle_not_counted_as_obfuscation():
    meta = norm.normalize_4layer("@user\u200b halo bang videonya seru", return_meta=True)
    assert meta["normalized_text"] == "<user> halo bang videonya seru"
    assert meta["zero_width_count"] == 1
    assert meta["has_obfuscation"] is False
    assert meta["obfuscation_types"] == []

    lexical = norm.normalize_4layer("@user\u200b halo bang videonya seru", profile="lexical")
    assert "<user>" not in lexical
    assert "bang" in lexical
    assert "video" in lexical
    assert "seru" in lexical


def test_zero_width_midword_stripped_cleanly():
    meta = norm.normalize_4layer("p\u200bu\u200cl\u200da\ufeffu\u2060\u00ad777", return_meta=True)
    assert meta["normalized_text"] == "pulau777"
    assert meta["zero_width_count"] == 6


@pytest.mark.parametrize(
    "raw_text,expected_norm,expected_obf_types",
    [
        ("❤️ 𝑴0𝑵𝑨4𝑫 ❤︎", "mona4d", {"unicode_styling", "leetspeak"}),
        ("di🄿🅄🄻🄰🅄777", "di pulau777", {"unicode_styling", "camelcase_merge"}),
        ("🅿🆄🅻🅰🆄777", "pulau777", {"unicode_styling"}),
        ("🇵🇺🇱🇦🇺777", "pulau777", {"unicode_styling"}),
        ("BOWO⑦⑦", "bowo77", {"unicode_styling"}),
        ("𝐌𝐀𝐍𝗗𝗔𝙇𝙄𝙆𝘼❼❼", "mandalika77", {"unicode_styling"}),
        ("ᴛᴇʟᴀᴛ 6 ᴛʜᴜɴ", "telat 6 thun", {"unicode_styling"}),
        ("ℋℴ𝓀𝒾 cuan", "hoki cuan", {"unicode_styling"}),
        ("ℋℴ𝓀𝒾 888", "hoki888", {"unicode_styling", "space_split"}),
        ("PR0BE𐊗855", "probet855", {"unicode_styling", "leetspeak"}),
        ("𝐷𝑂Я𝑨77 pasτi", "dora77 pasti", {"unicode_styling", "homoglyph"}),
        ("𝘼𝐸ЯО88", "aero88", {"unicode_styling", "homoglyph"}),
        ("𝑀Λ𝑁𝐷𝐴𝐿И𝐾𝐴77", "mandalika77", {"unicode_styling", "homoglyph"}),
        ("ρüℓAυ𝟩7𝟳", "pulau777", {"unicode_styling", "homoglyph", "camelcase_merge"}),
        ("P͟͟U͟͟L͟͟A͟͟U͟͟W͟͟I͟͟N͟͟", "pulauwin", {"combining_marks"}),
        ("P͓̽U͓̽L͓̽A͓̽U͓̽W͓̽I͓̽N͓̽", "pulauwin", {"combining_marks"}),
        ("S̲U̲G̲E̲S̲4̲D̲", "suges4d", {"combining_marks"}),
        ("diP͟͟U͟͟L͟͟A͟͟U͟͟W͟͟I͟͟N͟͟", "di pulauwin", {"combining_marks", "camelcase_merge"}),
        ("P/U/L/A/U/W/I/N", "pulauwin", {"separator_split"}),
        ("𝐏/𝐔/𝐋/𝐀/𝐔/𝐖/𝐈/𝐍", "pulauwin", {"unicode_styling", "separator_split"}),
        ("P.U.L.A.U.W.I.N", "pulauwin", {"separator_split"}),
        ("P_U_L_A_U_W_I_N", "pulauwin", {"separator_split"}),
        ("P|U|L|A|U|W|I|N", "pulauwin", {"separator_split"}),
        ("de po", "depo", {"space_split"}),
        ("P UL 4 U W 1 N", "pulauwin", {"space_split", "leetspeak"}),
        ("PU LA U 7 7 7", "pulau777", {"space_split"}),
        ("PU LA U777", "pulau777", {"space_split"}),
        ("PULAU    777", "pulau777", {"space_split"}),
        ("Ｐ ＵＬ 4 Ｕ Ｗ 1 Ｎ", "pulauwin", {"unicode_styling", "space_split", "leetspeak"}),
        ("17:22 Satu kata buat ⭐ 𝗦 𝗜𝗔𝗣𝟰𝟲 ⭐: KEREN!", "17 22 satu kata buat siap46 keren", {"unicode_styling", "space_split"}),
        ("diPulau777", "di pulau777", {"camelcase_merge"}),
        ("MantappPulau777", "mantapp pulau777", {"camelcase_merge"}),
        ("GAmpangMenang", "gampang menang", {"camelcase_merge"}),
        ("MainDiPuLau777", "main di pulau777", {"camelcase_merge"}),
        ("dipulauwin", "di pulauwin", {"camelcase_merge"}),
        ("g4c0r", "gacor", {"leetspeak"}),
        ("PUL4UW1N", "pulauwin", {"leetspeak"}),
        ("m0na4d", "mona4d", {"leetspeak"}),
        ("s1ap46", "siap46", {"leetspeak"}),
    ],
)
def test_all_7_obfuscation_types_normalized_and_flagged(raw_text, expected_norm, expected_obf_types):
    meta = norm.normalize_4layer(raw_text, profile="neural", return_meta=True)
    assert meta["normalized_text"] == expected_norm
    assert meta["has_obfuscation"] is True
    assert expected_obf_types.issubset(set(meta["obfuscation_types"])), (
        f"Expected {expected_obf_types} in {meta['obfuscation_types']} for {raw_text!r}"
    )


def test_space_merge_protects_common_2letter_indonesian_words():
    sentence = "di ke yg ga gk ya lu lo ni tu ku mu se si eh oh ok bg om"
    meta = norm.normalize_4layer(sentence, return_meta=True)
    assert meta["normalized_text"] == sentence
    assert meta["space_split_count"] == 0
    assert meta["has_obfuscation"] is False

    prefixed = norm.normalize_4layer("di P U L A U 7 7 7 dan ke M O N A 4 D", return_meta=True)
    assert prefixed["normalized_text"] == "di pulau777 dan ke mona4d"
    assert prefixed["space_split_count"] >= 2

    non_merge = norm.normalize_4layer("di po", return_meta=True)
    assert non_merge["normalized_text"] == "di po"
    assert non_merge["space_split_count"] == 0


@pytest.mark.parametrize(
    "raw_text,expected_norm",
    [
        ("sport77 selalu seru", "sport77 selalu seru"),
        ("nonton liga1 dan u23", "nonton liga1 dan u23"),
        ("main ps5 bareng cr7", "main ps5 bareng cr7"),
        ("liga1nya seru dan ps5ku baru", "liga1nya seru dan ps5ku baru"),
        ("skor akhir 2-1 di menit 88", "skor akhir 2-1 di menit 88"),
        ("Borussia Dortmund 4 - 1 tahun 2025 dan 2026", "borussia dortmund 4 1 tahun 2025 dan 2026"),
        ("pulau777 mona4d siap46 probet855", "pulau777 mona4d siap46 probet855"),
        ("slot888 win999 dora77 aero88 berkah99", "slot888 win999 dora77 aero88 berkah99"),
        ("slot138 win303 wbtoto168", "slot138 win303 wbtoto168"),
    ],
)
def test_numeric_whitelist_scores_years_and_site_suffixes_protected(raw_text, expected_norm):
    meta = norm.normalize_4layer(raw_text, return_meta=True)
    assert meta["normalized_text"] == expected_norm
    assert meta["leetspeak_count"] == 0
    assert meta["has_obfuscation"] is False


@pytest.mark.parametrize(
    "raw_text,expected_norm",
    [
        ("pemain timnas gacor banget menang terus", "pemain timnas gacor banget menang terus"),
        ("Persib gacor menang 2-1 lawan Persija", "persib gacor menang 2-1 lawan persija"),
        ("BERENTI BERJUDI STOP DEPOSIT", "berenti berjudi stop deposit"),
        ("banyak bot judol dan spam anti-judol blokir korban", "banyak bot judol dan spam anti judol blokir korban"),
        ("🇮🇩 Mantap timnas Indonesia", "mantap timnas indonesia"),
        ("Gak sia² nonton ini", "gak sia2 nonton ini"),
        ("Diren̈ datang s/d selesai", "diren datang s d selesai"),
    ],
)
def test_hard_negatives_and_non_obfuscation_exclusions(raw_text, expected_norm):
    meta = norm.normalize_4layer(raw_text, return_meta=True)
    assert meta["normalized_text"] == expected_norm
    assert meta["has_obfuscation"] is False
    assert meta["obfuscation_types"] == []


def test_layer4_urls_mentions_elongation_and_domain_slang():
    raw = (
        "@Budi_99 cek https://youtu.be/abc123 dan www.example.com/path! "
        "trossss gedeee gacoooor gachor gacir jepe jepey wede mekswin jakpot dftr mantapp"
    )
    neural = norm.normalize_4layer(raw, profile="neural")
    assert neural == (
        "<user> cek <url> dan <url> tros gede gacor gacor gacor jp jp wd maxwin jackpot daftar mantapp"
    )

    attached_url = norm.normalize_4layer("kerenhttps://media.tenor.com/demo.gif😂")
    assert attached_url == "keren <url>"

    lexical = norm.normalize_4layer("@Budi_99 cek https://youtu.be/abc123 gachor jepey", profile="lexical")
    assert lexical == "cek <url> gacor jp"


def test_neural_vs_lexical_profile_policy():
    sample = "Jangan main di situs ini, tidak boleh gak stop berhenti bukan anti blokir korban bot mempromosikan pulau777"
    neural = norm.normalize_4layer(sample, profile="neural")
    for token in ("jangan", "di", "tidak", "gak", "stop", "berhenti", "bukan", "anti", "blokir", "korban", "bot", "mempromosikan", "pulau777"):
        assert token in neural.split()

    lexical = norm.normalize_4layer(sample, profile="lexical")
    lex_tokens = set(lexical.split())
    for kept in ("jangan", "berhenti", "tidak", "stop", "bukan", "anti", "blokir", "korban", "bot", "pulau777"):
        assert kept in lex_tokens
    assert "promosi" in lex_tokens
    assert "di" not in lex_tokens
    assert "gak" not in lex_tokens


def test_lexical_sastrawi_import_fallback(monkeypatch):
    monkeypatch.setattr(norm, "StemmerFactory", None)
    monkeypatch.setattr(norm, "StopWordRemoverFactory", None)
    monkeypatch.setattr(norm, "_SASTRAWI_STEMMER", None)
    monkeypatch.setattr(norm, "_SASTRAWI_STOPWORDS", None)
    monkeypatch.setattr(norm, "_STEM_CACHE", {})

    out = norm.normalize_4layer("yang jangan mempromosikan pulau777 dan gak stop", profile="lexical")
    assert "jangan" in out.split()
    assert "tidak" in out.split()
    assert "stop" in out.split()
    assert "pulau777" in out.split()
    assert "yang" not in out.split()


@pytest.mark.parametrize(
    "raw_text",
    [
        "",
        "@user\u200b halo bang videonya seru",
        "❤️ 𝑴0𝑵𝑨4𝑫 ❤︎",
        "di🄿🅄🄻🄰🅄777",
        "𝐷𝑂Я𝑨77 pasτi",
        "P͟͟U͟͟L͟͟A͟͟U͟͟W͟͟I͟͟N͟͟",
        "𝐏/𝐔/𝐋/𝐀/𝐔/𝐖/𝐈/𝐍",
        "de po",
        "P UL 4 U W 1 N",
        "PU LA U 7 7 7",
        "GAmpangMenang MainDiPuLau 777",
        "dipulauwin",
        "skor 2-1 sport77 liga1 ps5 cr7 u23 tahun 2025",
        "trossss gedeee gacoooor gachor gacir jepe jepey wede mekswin jakpot dftr",
        "Jangan berhenti, bukan anti-judol blokir korban bot mempromosikan https://youtu.be/x",
        "Swert Bonanja gacir, jepe tiap maen",
        "00:20 salfok sama hp nya, itu 𝗣𝗦𝗧𝗢𝗧𝗢𝟗𝟗 ya ka ?? 🫣",
    ],
)
def test_idempotency_both_profiles(raw_text):
    n1 = norm.normalize_4layer(raw_text, profile="neural")
    n2 = norm.normalize_4layer(n1, profile="neural")
    assert n2 == n1

    l1 = norm.normalize_4layer(raw_text, profile="lexical")
    l2 = norm.normalize_4layer(l1, profile="lexical")
    assert l2 == l1


def test_cli_batch_normalize_csv_and_combined(tmp_path):
    v1_csv = tmp_path / "v1.csv"
    v2_csv = tmp_path / "v2.csv"
    out_csv = tmp_path / "dataset_normalized_4layer.csv"
    summary_json = tmp_path / "norm_summary.json"

    fields = ["comment_id", "video_id", "domain_category", "raw_text"]
    v1_rows = [
        {"comment_id": "c1", "video_id": "v1", "domain_category": "Gaming", "raw_text": "❤️ 𝑴0𝑵𝑨4𝑫 ❤︎"},
        {"comment_id": "c2", "video_id": "v1", "domain_category": "Gaming", "raw_text": "   "},
    ]
    v2_rows = [
        {"comment_id": "c1", "video_id": "v1", "domain_category": "Gaming", "raw_text": "duplicate c1"},
        {"comment_id": "c3", "video_id": "v2", "domain_category": "Bola", "raw_text": "@user\u200b timnas gacor 2-1"},
    ]
    for p, rows in ((v1_csv, v1_rows), (v2_csv, v2_rows)):
        with p.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    exit_code = norm.main(
        [
            "--input-csv", str(v1_csv),
            "--output-csv", str(out_csv),
            "--summary-json", str(summary_json),
        ]
    )
    assert exit_code == 0
    assert out_csv.exists()
    assert summary_json.exists()

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary["total_input_rows"] == 2
    assert summary["dropped_empty_rows"] == 1
    assert summary["normalized_rows"] == 1
    assert summary["obfuscated_rows"] == 1

    with out_csv.open("r", encoding="utf-8-sig", newline="") as f:
        loaded = list(csv.DictReader(f))
    assert len(loaded) == 1
    assert loaded[0]["text_raw_minimal"] == "❤️ 𝑴0𝑵𝑨4𝑫 ❤︎"
    assert loaded[0]["text_norm_neural"] == "mona4d"
    assert loaded[0]["text_norm_lexical"] == "mona4d"
    assert loaded[0]["has_obfuscation"] == "True"
    assert set(loaded[0]["obfuscation_types"].split("|")) == {"unicode_styling", "leetspeak"}

    combined_out = tmp_path / "combined.csv"
    combined_summary = norm.batch_normalize_csv(
        output_csv=combined_out,
        summary_json=None,
        use_combined=True,
        v1_csv=v1_csv,
        v2_csv=v2_csv,
    )
    assert combined_summary["total_input_rows"] == 3
    assert combined_summary["dropped_empty_rows"] == 1
    assert combined_summary["normalized_rows"] == 2
