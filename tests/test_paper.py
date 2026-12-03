"""The tables of the paper from the released results in results/."""
from nwyt.paper import breaking_tables, fixing_tables


def test_tables_1_and_2_match_the_paper():
    assert breaking_tables.check() == []
    rows = {r["suite"]: r for r in breaking_tables.table1()}
    assert (rows["libero_10"]["A"], rows["libero_10"]["G"], rows["libero_10"]["A-G"]) == ("34.1", "13.6", "20.1")


def test_table_3_and_the_contrasts_match_the_paper():
    assert fixing_tables.check() == []
