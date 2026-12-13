"""Exact-filter tests: place, date, year, indoor/outdoor and people.
These filters are database queries, so they are either right or wrong: no benchmark needed.

    pip install pytest
    pytest -q
"""
import importlib
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PHOTOS = [
    # filename, (y, m, d), address, setting, people
    ("rome_day.jpg", (2023, 5, 2), "Via del Corso, Rome, Lazio, 00186, Italia", "outdoor", 2),
    ("rome_dinner.jpg", (2023, 5, 3), "Via Roma, Rome, Lazio, 00187, Italia", "indoor", 4),
    ("london_eye.jpg", (2024, 1, 15), "Westminster Bridge Rd, London, England, SE1 7PB, United Kingdom", "outdoor", 1),
    ("london_pub.jpg", (2024, 1, 16), "Fleet St, London, England, EC4A 2DY, United Kingdom", "indoor", 6),
    ("kerala_rain.jpg", (2022, 6, 30), "MG Road, Kochi, Kerala, 682016, India", "outdoor", 0),
    ("no_gps.jpg", (2021, 12, 25), "N/A", "indoor", 3),
    ("undescribed.jpg", (2024, 8, 1), "Main St, Rome, Lazio, 00100, Italia", None, None),
]


@pytest.fixture()
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTO_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("PHOTO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PHOTO_EMBEDDINGS_DIR", str(tmp_path / "emb"))
    import config
    importlib.reload(config)
    import db as dbmod
    importlib.reload(dbmod)
    dbmod.init_db()
    for fn, (y, m, d), addr, setting, people in PHOTOS:
        dbmod.add_photo(fn, y, m, d, addr)
        if setting:
            dbmod.save_description(fn, {"description": f"test photo {fn}", "setting": setting, "people_count": people}, "clip")
    return dbmod


def test_short_place_takes_the_city(db):
    assert db.short_place("Via del Corso, Rome, Lazio, 00186, Italia") == "Rome"
    assert db.short_place("Westminster Bridge Rd, London, England, SE1 7PB, United Kingdom") == "London"
    assert db.short_place("N/A") is None
    assert db.short_place(None) is None


def test_year(db):
    assert db.filter_photos(year=2023) == ["rome_day.jpg", "rome_dinner.jpg"]
    assert db.filter_photos(year=1999) == []


def test_place_matches_any_part_of_the_address(db):
    assert set(db.filter_photos(place="rome")) == {"rome_day.jpg", "rome_dinner.jpg", "undescribed.jpg"}
    assert set(db.filter_photos(place="United Kingdom")) == {"london_eye.jpg", "london_pub.jpg"}
    assert db.filter_photos(place="Paris") == []


def test_photos_in_place_uses_the_short_name(db):
    assert set(db.photos_in_place("London")) == {"london_eye.jpg", "london_pub.jpg"}


def test_date_range_is_inclusive(db):
    assert db.filter_photos(date_from="2024-01-15", date_to="2024-01-16") == ["london_eye.jpg", "london_pub.jpg"]
    assert db.filter_photos(date_from="2024-01-16", date_to="2024-01-16") == ["london_pub.jpg"]


def test_setting_only_returns_described_photos(db):
    outdoor = set(db.filter_photos(setting="outdoor"))
    assert outdoor == {"rome_day.jpg", "london_eye.jpg", "kerala_rain.jpg"}
    assert "undescribed.jpg" not in outdoor


def test_people_counts(db):
    assert set(db.filter_photos(min_people=4)) == {"rome_dinner.jpg", "london_pub.jpg"}
    assert db.filter_photos(min_people=1, max_people=1) == ["london_eye.jpg"]
    assert db.filter_photos(max_people=0) == ["kerala_rain.jpg"]


def test_filters_combine(db):
    assert db.filter_photos(year=2024, setting="indoor", place="london") == ["london_pub.jpg"]
    assert db.filter_photos(year=2023, setting="outdoor", min_people=3) == []


def test_within_refines_previous_results(db):
    previous = ["london_pub.jpg", "rome_day.jpg", "kerala_rain.jpg"]
    assert set(db.filter_photos(setting="outdoor", within=previous)) == {"rome_day.jpg", "kerala_rain.jpg"}


def test_place_counts_skip_missing_locations(db):
    counts = dict((p["name"], p["count"]) for p in db.place_counts())
    assert counts == {"Rome": 3, "London": 2, "Kochi": 1}


def test_year_counts(db):
    assert db.year_counts() == {2021: 1, 2022: 1, 2023: 2, 2024: 3}
