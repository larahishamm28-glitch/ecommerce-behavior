"""Short-term sales estimates for a filtered daily time series."""
import pandas as pd


def daily_sales(events, start, end):
    """Count dates with no matching events as zero within the selected period."""
    calendar = pd.date_range(start, end, name="date")
    totals = events.groupby("date")[["purchases", "revenue"]].sum()
    return totals.reindex(calendar, fill_value=0)


def forecast(history, days=7):
    """Average the two most recent observations for each weekday."""
    if len(history) < 14 or not 1 <= days <= 7:
        raise ValueError("Use at least 14 calendar days and a horizon of 1 to 7 days.")
    recent = history.tail(14)
    averages = recent.groupby(recent.index.dayofweek).mean()
    future = pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=days, name="date")
    return averages.loc[future.dayofweek].set_axis(future)


def validation_error(history):
    """Mean absolute daily error on the last week, using only earlier data."""
    if len(history) < 21:
        return None
    predicted = forecast(history.iloc[:-7])
    return (predicted - history.tail(7)).abs().mean()
