"""Shared sample page and search hit."""

from report_comparator.retrieval.search import Hit

PAGE = ("Consolidated Statement of Profit and Loss\n(₹ crores)\nNote\nYear ended\nMarch 31, 2026\n"
        "Revenue from operations\n12\n2,67,021\n2,55,324\nOther income\n13")


def hit(text=PAGE, cos=0.8, company="TCS", page=167):
    return Hit(f"{company}-p{page:04d}", company, f"{company} report", "x.pdf", page, text, cos, 0.03)
