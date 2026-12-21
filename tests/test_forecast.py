import unittest

import pandas as pd

from dashboard.forecast import daily_sales, forecast, validation_error


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.history = pd.DataFrame(
            {"purchases": range(21), "revenue": [10 * i for i in range(21)]},
            index=pd.date_range("2019-10-11", periods=21, name="date"),
        )

    def test_matching_weekdays_across_month_boundary(self):
        result = forecast(self.history, 2)
        self.assertEqual(result.index[0], pd.Timestamp("2019-11-01"))
        self.assertEqual(result.purchases.tolist(), [10.5, 11.5])
        self.assertEqual(result.revenue.tolist(), [105, 115])

    def test_holdout_is_unseen(self):
        self.history.iloc[-7:] = 100
        self.assertAlmostEqual(validation_error(self.history).purchases, 93.5)

    def test_missing_days(self):
        events = self.history.iloc[:1].reset_index()
        result = daily_sales(events, "2019-10-11", "2019-10-13")
        self.assertEqual(result.revenue.tolist(), [0, 0, 0])
        self.assertEqual(len(result), 3)

    def test_short_history(self):
        with self.assertRaises(ValueError):
            forecast(self.history.head(13))
        self.assertIsNone(validation_error(self.history.head(20)))
