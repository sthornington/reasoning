"""Keep the low-memory result archive byte-compatible with the original formatter."""

import unittest

import markdown

import publish as p


class AggregateTables(unittest.TestCase):
    def test_standalone_tables_and_references(self):
        plain = "| Depth | Net |\n|---|---:|\n| 9 | 1 |\n"
        linked = plain.replace("9", "[model][link]")
        for text in (
            plain,
            "# Sample\n\n## Trial\n\n" + plain + "\n" + plain + "\nThe conclusion.\n",
            plain + "\n" + linked + "\n[link]: https://example.com/\n",
            "REPORTTABLEFRAGMENT1END\n\n" + plain,
            "```\n\n" + plain + "\n```\n",
            plain.replace("9", "<em>four</em>"),
            plain.replace("9", "m & n"),
            plain.rstrip(),
        ):
            with self.subTest(text=text):
                ref = markdown.Markdown(extensions=p.EXTENSIONS)
                new = markdown.Markdown(extensions=p.EXTENSIONS)
                self.assertEqual(p.aggregate_html(new, text), ref.convert(text))
                self.assertEqual(new.toc_tokens, ref.toc_tokens)
