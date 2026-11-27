# Evaluation

12 questions, embedding model `intfloat/multilingual-e5-small`, k=10.

**With filters:** recall@10 1.00, MRR 1.00 · **Vector search only:** recall@10 0.54, MRR 0.52 · **No-match questions correct:** 1/1 · **LLM answers correct:** 12/12

| Question | Filters extracted | Candidates | Recall@k | MRR | Recall@k (no filters) | MRR (no filters) | ms | LLM |
|---|---|---|---|---|---|---|---|---|
| Which larch decking boards do you have, and in what lengths? | `{"wood": "Lärche", "category": "Terrassendielen Holz"}` | 6 | 1.00 | 1.00 | 0.00 | 0.00 | 35 | ✅ answer |
| I need a thermo-ash board at least three metres long. | `{"wood": "Thermoesche", "category": "Terrassendielen Holz", "min_length_mm": 3000}` | 8 | 1.00 | 1.00 | 0.38 | 1.00 | 30 | ✅ answer |
| Are any ipe boards on promotion? | `{"wood": "Ipé", "category": "Terrassendielen Holz", "promotion": true}` | 1 | 1.00 | 1.00 | 0.00 | 0.00 | 25 | ✅ answer |
| Do you sell teak garden furniture? | `{"wood": "Teak"}` | 0 | – | – | – | – | 1 | ✅ no_match |
| What do you have for a terrace? | `{}` | 129 | – | – | – | – | 20 | ✅ clarify |
| Which larch decking boards are in stock in Landquart? | `{"wood": "Lärche", "category": "Terrassendielen Holz", "branch": "Landquart"}` | 4 | 1.00 | 1.00 | 0.00 | 0.00 | 25 | ✅ answer |
| Do you have a WPC substructure? | `{"category": "Terrassen-Unterkonstruktionen"}` | 42 | 1.00 | 1.00 | 1.00 | 1.00 | 24 | ✅ answer |
| Habt ihr Terrassendielen aus Robinie? | `{"wood": "Robinie", "category": "Terrassendielen Holz"}` | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 23 | ✅ answer |
| Do you have swiss stone pine decking boards? | `{"wood": "Arve", "category": "Terrassendielen Holz"}` | 2 | 1.00 | 1.00 | 0.00 | 0.00 | 20 | ✅ answer |
| Tell me about article 1350152, is it larch? | `{"article_no": "1350152"}` | 1 | 1.00 | 1.00 | 1.00 | 0.20 | 15 | ✅ answer |
| I need an Accoya substructure for my deck. | `{"wood": "Accoya", "category": "Terrassen-Unterkonstruktionen"}` | 2 | 1.00 | 1.00 | 1.00 | 1.00 | 18 | ✅ answer |
| Qlick Light aluminium profiles for 140 mm boards | `{}` | 129 | 1.00 | 1.00 | 1.00 | 1.00 | 24 | ✅ answer |
