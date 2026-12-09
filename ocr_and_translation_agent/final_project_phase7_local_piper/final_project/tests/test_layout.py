import random
import unittest

from app.services.text.layout import analyze_layout, layout_to_text, order_lines
from tests.helpers import make_crop

H = 20


def col_lines(prefix, x, y0, n, w=200, gap=6, start=0):
    return [make_crop(f"{prefix}{i + start}", x=x, y=y0 + i * (H + gap), w=w, h=H, cid=f"{prefix}{i + start}")
            for i in range(n)]


def texts(layout):
    return layout_to_text(layout)


class SingleColumnTests(unittest.TestCase):
    def test_lines_and_paragraphs_by_vertical_spacing(self):
        frags = col_lines("a", 0, 0, 3) + col_lines("b", 0, 3 * (H + 6) + 40, 2)  # 46px gap before b0
        lay = analyze_layout(frags)
        self.assertEqual(lay.columns, 1)
        self.assertEqual(texts(lay), "a0\na1\na2\n\nb0\nb1")
        self.assertEqual([b.kind for b in lay.blocks], ["paragraph", "paragraph"])

    def test_heading_detected_by_size_and_isolation(self):
        title = make_crop("Annual Report", x=0, y=0, w=300, h=40, cid="t")
        body = col_lines("p", 0, 70, 3, w=400)
        lay = analyze_layout([title] + body)
        self.assertEqual([b.kind for b in lay.blocks], ["heading", "paragraph"])
        iso = analyze_layout([make_crop("Introduction", w=120, h=H, cid="i")] + col_lines("p", 0, 60, 3, w=400))
        self.assertEqual(iso.blocks[0].kind, "heading")

    def test_irregular_spacing_blocks_not_merged(self):
        ys = [0, 26, 52, 120, 146, 190]  # gaps 6,6,68,6,24
        frags = [make_crop(f"l{i}", y=y, w=300, h=H, cid=f"l{i}") for i, y in enumerate(ys)]
        self.assertEqual(texts(analyze_layout(frags)), "l0\nl1\nl2\n\nl3\nl4\n\nl5")

    def test_order_independent_of_input_order_and_ids(self):
        frags = col_lines("z", 0, 0, 6)
        shuffled = frags[:]
        random.Random(3).shuffle(shuffled)
        for i, f in enumerate(reversed(shuffled)):
            f.crop_id = f"id{i}"  # ids must not matter
        self.assertEqual(texts(analyze_layout(shuffled)), "z0\nz1\nz2\nz3\nz4\nz5".replace("\nz", "\nz"))

    def test_ragged_right_single_column_is_not_split(self):
        widths = [300, 120, 280, 90, 310, 150]
        frags = [make_crop(f"r{i}", x=0, y=i * 26, w=w, h=H, cid=f"r{i}") for i, w in enumerate(widths)]
        lay = analyze_layout(frags)
        self.assertEqual(lay.columns, 1)
        self.assertEqual(texts(lay), "\n".join(f"r{i}" for i in range(6)))

    def test_page_number_in_margin_does_not_create_a_column(self):
        frags = col_lines("t", 0, 0, 6, w=400) + [make_crop("12", x=520, y=300, w=20, h=H, cid="pn")]
        lay = analyze_layout(frags)
        self.assertEqual(lay.columns, 1)
        self.assertEqual(texts(lay).split("\n")[-1], "12")


class MultiColumnTests(unittest.TestCase):
    def test_two_columns_ltr_read_left_column_first(self):
        frags = col_lines("L", 0, 0, 5, w=200) + col_lines("R", 260, 0, 5, w=200)
        random.Random(1).shuffle(frags)
        lay = analyze_layout(frags)
        self.assertEqual((lay.columns, lay.direction), (2, "ltr"))
        self.assertEqual(texts(lay), "L0\nL1\nL2\nL3\nL4\n\nR0\nR1\nR2\nR3\nR4")
        self.assertEqual({f.column_index for f in frags if f.crop_id.startswith("R")}, {1})

    def test_two_columns_rtl_read_right_column_first(self):
        right = [make_crop(f"ر{i}", x=260, y=i * 26, w=200, h=H, cid=f"r{i}") for i in range(5)]
        left = [make_crop(f"ل{i}", x=0, y=i * 26, w=200, h=H, cid=f"l{i}") for i in range(5)]
        lay = analyze_layout(left + right)
        self.assertEqual((lay.columns, lay.direction), (2, "rtl"))
        lines = texts(lay).replace("\n\n", "\n").split("\n")
        self.assertEqual(lines, [f"ر{i}" for i in range(5)] + [f"ل{i}" for i in range(5)])

    def test_three_columns(self):
        frags = []
        for c, x in enumerate((0, 230, 460)):
            frags += col_lines(f"c{c}_", x, 0, 4, w=200)
        lay = analyze_layout(frags)
        self.assertEqual(lay.columns, 3)
        order = [f"c{c}_{i}" for c in range(3) for i in range(4)]
        self.assertEqual([l[0].text for l in lay.lines], order)

    def test_full_width_heading_and_footer_around_columns(self):
        head = make_crop("TITLE", x=0, y=0, w=460, h=36, cid="head")
        foot = make_crop("footer", x=0, y=400, w=460, h=H, cid="foot")
        frags = [foot, head] + col_lines("L", 0, 60, 4) + col_lines("R", 260, 60, 4)
        lay = analyze_layout(frags)
        self.assertEqual(lay.columns, 2)
        self.assertEqual([l[0].text for l in lay.lines],
                         ["TITLE", "L0", "L1", "L2", "L3", "R0", "R1", "R2", "R3", "footer"])
        self.assertEqual(lay.blocks[0].kind, "heading")
        self.assertIsNone(head.column_index)

    def test_full_width_paragraph_between_two_column_zones(self):
        mid = make_crop("FULL WIDTH LINE", x=0, y=150, w=460, h=H, cid="mid")
        frags = (col_lines("L", 0, 0, 4) + col_lines("R", 260, 0, 4)
                 + [mid] + col_lines("M", 0, 190, 3) + col_lines("N", 260, 190, 3))
        got = [l[0].text for l in analyze_layout(frags).lines]
        self.assertEqual(got, ["L0", "L1", "L2", "L3", "R0", "R1", "R2", "R3", "FULL WIDTH LINE",
                               "M0", "M1", "M2", "N0", "N1", "N2"])

    def test_blocks_in_different_columns_never_merged(self):
        frags = col_lines("L", 0, 0, 3) + col_lines("R", 260, 0, 3)
        kinds = {(b.column, b.text) for b in analyze_layout(frags).blocks}
        self.assertEqual(kinds, {(0, "L0\nL1\nL2"), (1, "R0\nR1\nR2")})

    def test_unrelated_stair_step_blocks_are_not_treated_as_columns(self):
        frags = col_lines("a", 0, 0, 3, w=200) + col_lines("b", 300, 400, 3, w=200)
        self.assertEqual(analyze_layout(frags).columns, 1)


class MixedContentTests(unittest.TestCase):
    def test_arabic_line_with_embedded_english_is_rtl(self):
        frags = [make_crop("مرحبا", x=300, cid="a"), make_crop("Wi-Fi", x=200, cid="b"),
                 make_crop("بكم", x=0, cid="c")]
        self.assertEqual(texts(analyze_layout(frags)), "مرحبا Wi-Fi بكم")

    def test_english_line_with_arabic_word_is_ltr(self):
        frags = [make_crop("Hello", x=0, cid="a"), make_crop("مرحبا", x=120, cid="b"),
                 make_crop("world today", x=240, cid="c")]
        self.assertEqual(texts(analyze_layout(frags)), "Hello مرحبا world today")

    def test_mixed_lines_page_direction_follows_dominant_script(self):
        frags = [make_crop("Hello", x=0, y=0, cid="a"), make_crop("مرحبا", x=200, y=0, cid="b")]
        # tie on letters (5 vs 5): falls back to LTR
        self.assertEqual(analyze_layout(frags).direction, "ltr")


class MetadataTests(unittest.TestCase):
    def test_original_metadata_preserved_and_reading_order_assigned(self):
        frags = col_lines("L", 0, 0, 2) + col_lines("R", 260, 0, 2)
        before = [(f.crop_id, f.bbox, f.text, f.confidence, f.model) for f in frags]
        analyze_layout(frags)
        self.assertEqual(before, [(f.crop_id, f.bbox, f.text, f.confidence, f.model) for f in frags])
        self.assertEqual(sorted(f.reading_order for f in frags), [0, 1, 2, 3])

    def test_empty_and_blank_fragments(self):
        lay = analyze_layout([make_crop("  "), make_crop("")])
        self.assertEqual((lay.blocks, lay.columns, order_lines([make_crop(" ")])), ([], 0, []))


if __name__ == "__main__":
    unittest.main()
