# concept drift: check prediction vs actual, and alert if the model is performing worse than it did in testing.
import os
import sys
import joblib
import numpy as np
import pandas as pd
import sentry_sdk
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from sentry_sdk.crons import monitor

MODEL_PATH = "models/random_forest.joblib"
ACTUALS_PATH = os.getenv("ACTUALS_PATH", "data/new_appointments.csv")
CRON_SCHEDULE = os.getenv("DRIFT_CRON", "0 6 * * *")

BASELINE_MAE = 8.54
ALERT_RATIO = 1.5
WINDOW_DAYS = 7


def daily_counts(path):
    """Appointment records -> booked appointments per clinic per day (same as the notebook)."""
    df = pd.read_csv(path, parse_dates=["AppointmentDateTime"])
    df["Date"] = df["AppointmentDateTime"].dt.normalize()
    booked = df[df["Status"].isin(["Completed", "No-Show"])]

    daily = booked.groupby(["ClinicName", "Date"]).size().reset_index(name="actual")
    daily["Clinic"] = daily["ClinicName"].str.replace("Nexora Care - ", "")

    day_info = df.groupby("Date")[["IsHoliday", "SeasonFlag"]].first()
    daily = daily.merge(day_info, left_on="Date", right_index=True)
    daily["IsHoliday"] = daily["IsHoliday"].astype(str).str.lower().eq("true").astype(int)
    daily["dow"] = daily["Date"].dt.dayofweek
    return daily


@monitor(monitor_slug="nexora-drift-check",
         monitor_config={"schedule": {"type": "crontab", "value": CRON_SCHEDULE}})
def run_drift_check():
    saved = joblib.load(MODEL_PATH)
    model, feature_columns = saved["model"], saved["feature_columns"]

    # Real volumes for the last 7 days
    daily = daily_counts(ACTUALS_PATH)
    recent = daily[daily["Date"] > daily["Date"].max() - pd.Timedelta(days=WINDOW_DAYS)]

    # What the model predicts for those same days
    X = pd.get_dummies(recent[["Clinic", "IsHoliday", "SeasonFlag", "dow"]],
                       columns=["Clinic", "SeasonFlag", "dow"], dtype=float)
    X = X.reindex(columns=feature_columns, fill_value=0)
    predicted = np.clip(model.predict(X), 0, None)

    # Average miss (MAE), compared with how the model did in testing
    mae = float(np.mean(np.abs(predicted - recent["actual"])))
    ratio = mae / BASELINE_MAE
    print(f"MAE last {WINDOW_DAYS} days: {mae:.2f} (baseline {BASELINE_MAE}, ratio {ratio:.2f})")
    sentry_sdk.logger.info("Drift check: MAE {mae} (ratio {ratio})", mae=round(mae, 2), ratio=round(ratio, 2))

    # Alert if it got much worse
    if ratio > ALERT_RATIO:
        sentry_sdk.set_context("drift", {"mae": mae, "baseline_mae": BASELINE_MAE, "ratio": ratio})
        sentry_sdk.capture_message("Model drift detected: accuracy dropped", level="warning")
        print("DRIFT DETECTED - alert sent to Sentry")
    else:
        print("No drift")


if __name__ == "__main__":
    sentry_sdk.init(dsn=os.getenv("SENTRY_DSN"), enable_logs=True)

    if "--once" in sys.argv:
        run_drift_check()
    else:
        scheduler = BlockingScheduler(timezone="UTC")
        scheduler.add_job(run_drift_check, CronTrigger.from_crontab(CRON_SCHEDULE, timezone="UTC"))
        print(f"Drift check scheduled: '{CRON_SCHEDULE}' (UTC). Ctrl+C to stop.")
        scheduler.start()

    sentry_sdk.flush()
