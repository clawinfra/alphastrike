"""
Unit tests for PerformanceTracker state persistence.

Covers the save_state / load_state round trip, which previously did not
restore any state (load_state read the file but discarded it).
"""

from datetime import UTC, datetime
from pathlib import Path

from src.adaptive.performance_tracker import (
    AssetPerformance,
    PerformanceTracker,
    RetuneTrigger,
    Trade,
)


def _make_trade(symbol: str, pnl: float, pnl_r: float) -> Trade:
    now = datetime.now(UTC)
    return Trade(
        trade_id=f"{symbol}-{pnl}",
        symbol=symbol,
        side="LONG",
        entry_price=100.0,
        exit_price=100.0 + pnl,
        size=1.0,
        entry_time=now,
        exit_time=now,
        pnl=pnl,
        pnl_r=pnl_r,
        fees=0.1,
        conviction_score=0.7,
        regime="TREND",
        exit_reason="TAKE_PROFIT" if pnl > 0 else "STOP_LOSS",
    )


def test_save_load_round_trip_restores_performance(tmp_path: Path) -> None:
    tracker = PerformanceTracker()
    tracker.record_trade(_make_trade("BTCUSDT", 50.0, 1.0))
    tracker.record_trade(_make_trade("BTCUSDT", -20.0, -0.5))
    tracker.record_trade(_make_trade("ETHUSDT", 30.0, 0.8))

    state_file = tmp_path / "tracker_state.json"
    tracker.save_state(state_file)

    restored = PerformanceTracker()
    restored.load_state(state_file)

    original = tracker.get_all_performance()
    loaded = restored.get_all_performance()

    assert set(loaded.keys()) == set(original.keys())
    for symbol, perf in original.items():
        assert isinstance(loaded[symbol], AssetPerformance)
        assert loaded[symbol].to_dict() == perf.to_dict()


def test_load_state_restores_triggers(tmp_path: Path) -> None:
    tracker = PerformanceTracker()
    tracker._triggers.append(
        RetuneTrigger(
            symbol="BTCUSDT",
            trigger_type="DRAWDOWN_BREACH",
            severity="CRITICAL",
            reason="drawdown exceeded",
            current_value=0.08,
            threshold_value=0.05,
            timestamp=datetime.now(UTC),
        )
    )

    state_file = tmp_path / "tracker_state.json"
    tracker.save_state(state_file)

    restored = PerformanceTracker()
    restored.load_state(state_file)

    triggers = restored.get_pending_triggers()
    assert len(triggers) == 1
    assert isinstance(triggers[0], RetuneTrigger)
    assert triggers[0].to_dict() == tracker.get_pending_triggers()[0].to_dict()


def test_load_state_missing_file_is_noop(tmp_path: Path) -> None:
    tracker = PerformanceTracker()
    tracker.load_state(tmp_path / "does_not_exist.json")
    assert tracker.get_all_performance() == {}
    assert tracker.get_pending_triggers() == []
