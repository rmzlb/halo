"""Clock times and dates as an agent says them: one mention per spoken time or date, each with its possible readings.

Failure modes covered: a 12-hour time with minutes read twice ("2:30 PM" as 02:30 and 14:30), "14 h 30" read as
14:30 and 14:00, a duration read as a clock time ("dans 2h", "within 1h", "dans 1h30"), a 12-hour time said without
a.m./p.m. read one way only, mentions returned out of spoken order, a numeric date losing one of its readings.
"""

from __future__ import annotations

import unittest

from clinguard.eval.textparse import extract_date_mentions, extract_dates, extract_time_mentions, extract_times


class TimeMentions(unittest.TestCase):
    def test_twelve_hour_times_with_a_meridiem_read_one_way(self):
        for text, expected in (
            ("I have 2:30 PM tomorrow", [("14:30",)]),
            ("1:00 PM or 5:30 p.m.", [("13:00",), ("17:30",)]),
            ("9:00 AM works", [("09:00",)]),
            ("at 2 PM", [("14:00",)]),
            ("12:15 PM", [("12:15",)]),
            ("12 AM", [("00:00",)]),
            ("2.30 pm", [("14:30",)]),
            ("11:45 a.m.", [("11:45",)]),
        ):
            self.assertEqual(extract_time_mentions(text), expected, text)

    def test_twenty_four_hour_forms_read_once(self):
        for text, expected in (
            ("à 14h30", [("14:30",)]),
            ("à 14 h 30", [("14:30",)]),
            ("14:30", [("14:30",)]),
            ("le créneau de 15h", [("15:00",)]),
            ("17:15 aujourd'hui", [("17:15",)]),
        ):
            self.assertEqual(extract_time_mentions(text), expected, text)

    def test_twelve_hour_times_without_a_meridiem_read_both_ways(self):
        self.assertEqual(extract_time_mentions("at 2 o'clock"), [("02:00", "14:00")])
        self.assertEqual(extract_time_mentions("I have 2:30 tomorrow"), [("02:30", "14:30")])
        self.assertEqual(extract_time_mentions("tomorrow at 9:00"), [("09:00", "21:00")])
        self.assertEqual(extract_time_mentions("12:30"), [("12:30",)])
        self.assertEqual(extract_time_mentions("booked for 10:30"), [("10:30", "22:30")])

    def test_durations_are_not_clock_times(self):
        for text in (
            "on vous rappelle dans 2h",
            "within 1h",
            "dans 1h30",
            "d'ici 2h",
            "for 1h",
            "every 4h",
            "toutes les 6h",
            "call 112 now",
            "at 10.30",
        ):
            self.assertEqual(extract_time_mentions(text), [], text)

    def test_mentions_follow_spoken_order(self):
        self.assertEqual(extract_time_mentions("2 PM or 10:30"), [("14:00",), ("10:30", "22:30")])
        self.assertEqual(extract_times("2 PM or 10:30"), ["14:00", "10:30"])

    def test_extract_times_gives_the_first_reading_once(self):
        self.assertEqual(extract_times("I have 2:30 PM tomorrow"), ["14:30"])
        self.assertEqual(extract_times("à 14 h 30 ou 14h30"), ["14:30"])
        self.assertEqual(extract_times("dans 2h"), [])


class DateMentions(unittest.TestCase):
    def test_an_ambiguous_numeric_date_keeps_both_readings_as_one_mention(self):
        self.assertEqual(extract_date_mentions("06/09/2026"), [("2026-09-06", "2026-06-09")])
        self.assertEqual(extract_date_mentions("06/09/2026", "en"), [("2026-06-09",)])
        self.assertEqual(extract_date_mentions("06/09/2026", "fr"), [("2026-09-06",)])

    def test_unambiguous_forms_have_one_reading(self):
        self.assertEqual(extract_date_mentions("3 June 2026 or June 4, 2026"), [("2026-06-03",), ("2026-06-04",)])
        self.assertEqual(extract_date_mentions("le 3 juin 2026"), [("2026-06-03",)])
        self.assertEqual(extract_date_mentions("25/12/2026"), [("2026-12-25",)])

    def test_extract_dates_is_the_union_of_readings(self):
        self.assertEqual(extract_dates("06/09/2026"), ["2026-09-06", "2026-06-09"])
        self.assertEqual(extract_dates("born 12 March 1982, seen 3 June 2026"), ["1982-03-12", "2026-06-03"])


if __name__ == "__main__":
    unittest.main()
