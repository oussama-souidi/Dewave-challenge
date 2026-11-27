"""Articles that differ only in length must become one product. Run: python -m pytest"""
from catalog import group_into_products


def article(article_no, name="Terrassendiele Ipe", length_mm=3000, thickness_mm=21, width_mm=145,
            stock_branches=(), labels=()):
    return {"article_no": article_no, "name": name, "url": f"https://shop/{article_no}", "category": "Terrassendielen Holz",
            "wood": "Ipé", "length_mm": length_mm, "thickness_mm": thickness_mm, "width_mm": width_mm,
            "description": "", "specs": {"Holzart": "Ipé", "Länge": f"{length_mm} mm"},
            "stock_branches": list(stock_branches), "labels": list(labels)}


def test_lengths_of_one_product_are_grouped_and_sorted():
    products = group_into_products([(article("A", length_mm=4600), 0.8), (article("B", length_mm=2450), 0.9)])
    assert len(products) == 1
    assert products[0].lengths_mm == [2450, 4600]
    assert products[0].url == "https://shop/B"  # shortest length
    assert products[0].relevance == 0.9


def test_different_cross_section_or_name_is_a_different_product():
    products = group_into_products([
        (article("A"), 0.9),
        (article("B", width_mm=120), 0.8),
        (article("C", name="Terrassendiele Lärche"), 0.7),
    ])
    assert [product.variants[0].article_no for product in products] == ["A", "B", "C"]


def test_products_are_ordered_by_best_score_and_combine_stock_and_labels():
    products = group_into_products([
        (article("A", name="Low"), 0.5),
        (article("B", name="High", stock_branches=["Reiden"]), 0.9),
        (article("C", name="High", length_mm=5000, stock_branches=["Frauenfeld"], labels=["Aktion"]), 0.6),
    ])
    assert [product.name for product in products] == ["High", "Low"]
    assert products[0].branches_in_stock == ["Frauenfeld", "Reiden"]
    assert products[0].on_promotion
    assert "Länge" not in products[0].specs  # per-length spec is not a product spec
