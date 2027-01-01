"""Stock divergence ID uniqueness, per-file shard rules, and archive freeze (AGENTS.md 1.4)."""
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LEDGER = REPO_ROOT / "docs/STOCK_DIVERGENCES.md"
SHARDS_DIR = REPO_ROOT / "docs/stock-divergences"

# Legacy archive heading pattern (docs/STOCK_DIVERGENCES.md uses `:` and em-dash styles).
HEADING = re.compile(r"^[ ]{0,3}#+[ \t]+SD-([0-9]+[a-z]?)\b", re.MULTILINE)

# Per-file shard filename and line-1 heading patterns (docs/stock-divergences/README.md).
SHARD_FILENAME = re.compile(r"^SD-([1-9][0-9]*[a-z]?)\.md$")
SHARD_HEADING = re.compile(r"^###[ \t]+SD-([1-9][0-9]*[a-z]?):[ \t]+\S.*$")

# Historical IDs present in docs/STOCK_DIVERGENCES.md when frozen against new appends.
# Entries may migrate into docs/stock-divergences/SD-<id>.md, but no new SD-<id> may be
# added to docs/STOCK_DIVERGENCES.md and no frozen ID may be silently dropped.
FROZEN_ARCHIVE_IDS = frozenset({
    "14", "15", "19", "20", "21", "22", "24", "25",
    "26", "28", "29", "30", "31", "32", "33", "34",
    "36", "39", "40", "42", "43", "44", "45", "46",
    "47", "48", "49", "50", "51", "52", "53", "54",
    "55", "56", "57", "59", "60", "62", "63", "66",
    "67", "69", "70", "71", "72", "73", "74", "75",
    "76", "77", "78", "79", "80", "81", "82", "83",
    "84", "85", "86", "87", "88", "89", "90", "91",
    "92", "93", "94", "95", "96", "97", "98", "99",
    "100", "102", "103", "104", "105", "106", "107", "108",
    "109", "110", "111", "112", "113", "114", "115", "116",
    "117", "118", "119", "120", "121", "122", "123", "124",
    "125", "126", "127", "128", "129", "130", "132", "133",
    "135", "136", "137", "138", "139", "140", "141", "142",
    "144", "145", "146", "147", "148", "149", "150", "151",
    "152", "154", "155", "156", "157", "158", "159", "160",
    "161", "162", "163", "164", "165", "166", "167", "168",
    "169", "170", "171", "172", "173", "174", "175", "176",
    "177", "178", "179", "180", "181", "182", "185", "186",
    "187", "188", "189", "190", "191", "192", "193", "194",
    "195", "196", "197", "199", "200", "201", "202", "203",
    "204", "206", "207", "209", "210", "211", "213", "214",
    "215", "218", "219", "221", "230", "231", "232", "235",
    "236", "237", "238", "239", "240", "241", "242", "243",
    "244", "245", "246", "247", "248", "249", "250", "252",
    "253", "254", "255", "262", "268", "269", "270", "273",
    "278", "280", "281", "282", "283", "285", "286", "287",
    "292", "300", "301", "311", "322", "323", "1173v", "1818",
    "1818b", "1934", "1964", "1964b", "1964c", "1964d", "2209", "2320",
    "2334", "2373", "2888", "3145", "3222", "3224", "3265", "3278",
    "3312", "3315", "3323", "3343", "3368", "3438", "3462", "3535",
    "3536", "3840", "3840b", "3840c", "3841", "3845", "3845b", "3857",
    "3860", "3868", "3973", "4347", "4349", "4354", "4359", "4518",
    "4542", "4771", "4778", "4791", "4852", "4854", "4855", "4856",
    "4857", "4863", "4864", "4866", "4866b", "4866c", "4868", "4868b",
    "4875", "4926", "4959", "4961", "4987", "4994", "5029", "5031",
    "5059", "5070", "5111", "5141", "5144", "5145", "5158", "5158b",
    "5158c", "5158d", "5164", "5166", "5180", "5181", "5183", "5185",
    "5199", "5204", "5211", "5211b", "5221", "5223", "5226", "5239", "5239b",
    "5239c", "5255", "5258", "5263", "5265", "5265b", "5265c", "5270",
    "5274", "5295", "5295b", "5318", "5325", "5326", "5331", "5333",
    "5334", "5341", "5344", "5358",
})


def _sort_key(sd_id):
    match = re.fullmatch(r"([0-9]+)([a-z]?)", sd_id)
    return (int(match.group(1)), match.group(2))


def _canonical_id(sd_id):
    num, suffix = _sort_key(sd_id)
    return f"{num}{suffix}"


FENCE_OPEN = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")


def _extra_shard_headings(lines):
    """Return canonical SD-<id> headings appearing after line 1 outside fenced code blocks."""
    extras = []
    fence_char = None
    fence_len = 0
    for line in lines[1:]:
        match = FENCE_OPEN.match(line)
        if fence_char is not None:
            if (
                match
                and match.group(1)[0] == fence_char
                and len(match.group(1)) >= fence_len
                and not match.group(2).strip(" \t")
            ):
                fence_char = None
                fence_len = 0
            continue
        if match:
            marker = match.group(1)
            info = match.group(2)
            # CommonMark: backtick fence info strings cannot contain backticks.
            if marker[0] != "`" or "`" not in info:
                fence_char = marker[0]
                fence_len = len(marker)
                continue
        heading = HEADING.match(line)
        if heading:
            extras.append(_canonical_id(heading.group(1)))
    return extras


def duplicate_ids(text):
    ids = HEADING.findall(text)
    if not ids:
        raise ValueError("no SD-<id> headings found")
    canonical = [_canonical_id(sd_id) for sd_id in ids]
    return sorted((sd_id for sd_id, count in Counter(canonical).items() if count > 1), key=_sort_key)


def validate_divergence_store(
    ledger_path=LEDGER,
    shards_dir=SHARDS_DIR,
    frozen_archive_ids=FROZEN_ARCHIVE_IDS,
):
    """Validate archive freeze, shard line-1 headings, completeness, and global uniqueness.

    Returns a list of error strings (empty means valid).
    """
    errors = []
    seen = Counter()

    if ledger_path.exists():
        archive_text = ledger_path.read_text(encoding="utf-8")
        archive_ids = [_canonical_id(sd_id) for sd_id in HEADING.findall(archive_text)]
        archive_dups = sorted((sd for sd, c in Counter(archive_ids).items() if c > 1), key=_sort_key)
        if archive_dups:
            errors.append(f"duplicate SD IDs in {ledger_path.name}: {archive_dups}")
        unfrozen = sorted(set(archive_ids) - set(frozen_archive_ids), key=_sort_key)
        if unfrozen:
            errors.append(
                f"new SD IDs added to frozen {ledger_path.name} ({unfrozen}); "
                "add each new divergence as docs/stock-divergences/SD-<id>.md instead"
            )
        seen.update(archive_ids)

    if not shards_dir.is_dir():
        errors.append(f"missing shards directory: {shards_dir}")
        return errors

    for path in sorted(shards_dir.iterdir()):
        if path.name == "README.md":
            continue
        if not path.is_file() or path.suffix != ".md":
            errors.append(f"unexpected non-Markdown entry in {shards_dir.name}: {path.name}")
            continue
        match = SHARD_FILENAME.fullmatch(path.name)
        if not match:
            errors.append(
                f"invalid shard filename {path.name}; expected canonical ASCII SD-<id>.md (no leading zeros)"
            )
            continue
        expected_id = match.group(1)
        lines = path.read_text(encoding="utf-8").splitlines()
        first_line = lines[0] if lines else ""
        strict_match = SHARD_HEADING.fullmatch(first_line)
        if not strict_match or strict_match.group(1) != expected_id:
            errors.append(
                f"{path.name} line 1 must match '### SD-{expected_id}: <title>' "
                f"(found {first_line!r})"
            )
            continue
        extra_ids = _extra_shard_headings(lines)
        if extra_ids:
            errors.append(
                f"{path.name} must define exactly one SD-<id> heading on line 1 "
                f"(found extra headings: {extra_ids})"
            )
            continue
        seen[strict_match.group(1)] += 1

    if not seen:
        errors.append("no SD-<id> entries found in archive or shards directory")

    missing_frozen = sorted(set(frozen_archive_ids) - set(seen), key=_sort_key)
    if missing_frozen:
        errors.append(
            f"frozen SD IDs missing from both archive and shards: {missing_frozen}"
        )

    global_dups = sorted((sd for sd, c in seen.items() if c > 1), key=_sort_key)
    if global_dups:
        errors.append(f"SD IDs defined more than once across archive and shards: {global_dups}")

    return errors


class StockDivergenceIds(unittest.TestCase):
    def test_ledger_ids_are_unique_and_archive_is_frozen(self):
        errors = validate_divergence_store()
        self.assertEqual(errors, [], "\n".join(errors))

    def test_duplicates_are_found_in_both_heading_styles(self):
        colon, dash = "### SD-9001: a\n", "### SD-9001 \u2014 b\n"
        for text in (colon + colon, dash + dash, colon + dash):
            with self.subTest(text=text):
                self.assertEqual(duplicate_ids(text), ["9001"])
        self.assertEqual(duplicate_ids(colon + "### SD-900 \u2014 c\nSee SD-9001.\n"), [])

    def test_pr_number_suffix_ids_are_distinct_and_checked_for_duplicates(self):
        distinct = "### SD-2875: a\n### SD-2875b: b\n### SD-2875c \u2014 c\n"
        self.assertEqual(duplicate_ids(distinct), [])
        dup_suffix = "### SD-2875b: a\n### SD-2875b \u2014 b\n"
        self.assertEqual(duplicate_ids(dup_suffix), ["2875b"])

    def test_leading_zero_variants_are_reported_as_duplicates(self):
        self.assertEqual(duplicate_ids("### SD-12: a\n### SD-012 \u2014 b\n"), ["12"])
        self.assertEqual(duplicate_ids("### SD-2875b: a\n### SD-02875b \u2014 b\n"), ["2875b"])

    def test_a_ledger_without_headings_is_refused(self):
        for text in ("", "SD-9001: not a heading\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                duplicate_ids(text)

    def test_archive_freeze_rejects_new_ids_and_allows_lossless_migration(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ledger = root / "STOCK_DIVERGENCES.md"
            shards = root / "stock-divergences"
            shards.mkdir()
            (shards / "README.md").write_text("# Index\n", encoding="utf-8")
            frozen = frozenset({"1", "2"})

            # Adding new SD-5350 to archive fails (including indented, after list fence, or after unclosed comment)
            for snippet in (
                "### SD-1: a\n### SD-2: b\n### SD-5350: new\n",
                "### SD-1: a\n### SD-2: b\n  ### SD-5350: indented\n",
                "### SD-1: a\n### SD-2: b\n\n- ```\n  example\n  ```\n\n### SD-5350: new\n",
                "### SD-1: a\n### SD-2: b\n\n> <!-- note\n\n### SD-5350: new\n",
            ):
                with self.subTest(snippet=snippet):
                    ledger.write_text(snippet, encoding="utf-8")
                    errs = validate_divergence_store(ledger, shards, frozen)
                    self.assertTrue(any("frozen" in e and "5350" in e for e in errs), errs)

            # Silently dropping a frozen ID without migrating it into a shard fails
            ledger.write_text("### SD-1: a\n", encoding="utf-8")
            errs = validate_divergence_store(ledger, shards, frozen)
            self.assertTrue(any("missing" in e and "2" in e for e in errs), errs)

            # Migrating SD-2 into a shard and adding SD-5350 as a shard succeeds
            (shards / "SD-2.md").write_text("### SD-2: b\n", encoding="utf-8")
            (shards / "SD-5350.md").write_text("### SD-5350: new\n", encoding="utf-8")
            self.assertEqual(validate_divergence_store(ledger, shards, frozen), [])

            # Deleting the archive once all frozen IDs have migrated succeeds
            (shards / "SD-1.md").write_text("### SD-1: a\n", encoding="utf-8")
            ledger.unlink()
            self.assertEqual(validate_divergence_store(ledger, shards, frozen), [])

    def test_shard_validation_catches_duplicates_and_bad_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ledger = root / "STOCK_DIVERGENCES.md"
            shards = root / "stock-divergences"
            shards.mkdir()
            frozen = frozenset({"10"})
            ledger.write_text("### SD-10: a\n", encoding="utf-8")

            # Duplicate across archive and shard
            (shards / "SD-10.md").write_text("### SD-10: dup\n", encoding="utf-8")
            errs = validate_divergence_store(ledger, shards, frozen)
            self.assertTrue(any("more than once" in e and "10" in e for e in errs), errs)
            (shards / "SD-10.md").unlink()

            # Malformed line-1 headings (wrong ID, leading zero, wrong # count, suffix, HTML comment, empty)
            for bad_content in (
                "### SD-21: wrong\n",
                "### SD-020: leading zero heading\n",
                "####### SD-20: seven hashes\n",
                "## SD-20: two hashes\n",
                "### SD-20-other: trailing suffix\n",
                "### SD-20:\n",
                "### SD-20 — dash instead of colon\n",
                "<!-- comment --> ### SD-20: hidden on comment line\n",
                "\n### SD-20: blank line before heading\n",
            ):
                with self.subTest(bad_content=bad_content):
                    (shards / "SD-20.md").write_text(bad_content, encoding="utf-8")
                    errs = validate_divergence_store(ledger, shards, frozen)
                    self.assertTrue(any("SD-20" in e for e in errs), errs)
            (shards / "SD-20.md").unlink()

            # Leading-zero and non-ASCII-digit filenames are rejected
            for bad_name in ("SD-020.md", "SD-٢٠.md", "notes.md"):
                with self.subTest(bad_name=bad_name):
                    (shards / bad_name).write_text("### SD-20: bad name\n", encoding="utf-8")
                    errs = validate_divergence_store(ledger, shards, frozen)
                    self.assertTrue(any("invalid shard filename" in e for e in errs), errs)
                    (shards / bad_name).unlink()

            # Extra real divergence heading after line 1 is rejected (one divergence per file)
            for extra_content in (
                "### SD-20: first\n\n### SD-21: second\n",
                "### SD-20: first\n\n```markdown\n### SD-21: example\n```\n\n### SD-21: real\n",
                "### SD-20: first\n\n~~~markdown\n### SD-21: example\n~~~\n\n### SD-20: duplicate\n",
                "### SD-20: first\n\n  ## SD-22 \u2014 indented extra heading\n",
            ):
                with self.subTest(extra_content=extra_content):
                    (shards / "SD-20.md").write_text(extra_content, encoding="utf-8")
                    (shards / "SD-21.md").write_text("### SD-21: valid\n", encoding="utf-8")
                    errs = validate_divergence_store(ledger, shards, frozen)
                    self.assertTrue(any("SD-20.md" in e and "extra headings" in e for e in errs), errs)
                    (shards / "SD-21.md").unlink()
            (shards / "SD-20.md").unlink()

            # Valid line-1 heading with backtick or tilde fenced examples in the body passes cleanly
            for fenced_content in (
                "### SD-20: real heading\n\n"
                "```markdown\n### SD-21: fenced example\n```\n",
                "### SD-20: real heading\n\n"
                "~~~markdown\n### SD-21: tilde fenced example\n~~~\n",
                "### SD-20: real heading\n\n"
                "````markdown\n```\n### SD-21: nested fenced example\n```\n````\n",
            ):
                with self.subTest(fenced_content=fenced_content):
                    (shards / "SD-20.md").write_text(fenced_content, encoding="utf-8")
                    self.assertEqual(validate_divergence_store(ledger, shards, frozen), [])
            (shards / "SD-20.md").unlink()


if __name__ == "__main__":
    unittest.main()
