"""Offline regression for mixed-resolution feeds with a synthetic peer candle."""
import numpy as np
import pandas as pd
import pytest

from bnb_btc_strategy.market_data import align_previous_benchmark


@pytest.mark.parametrize("asset_unit, peer_unit", [("ns", "ns"), ("ms", "us"), ("us", "ms")])
def test_zero_volume_peer_matches_missing_row_across_time_units(asset_unit, peer_unit):
    stamps = pd.date_range("2024-01-01", periods=6, freq="15min", tz="UTC")
    asset = pd.DataFrame({"date": stamps.as_unit(asset_unit), "close": 50.0})
    # At 00:30 the feed repeats the 00:15 close with zero volume.
    peer = pd.DataFrame(
        {
            "close": [100.0, 101.0, 101.0, 103.0, 104.0, 105.0],
            "volume": [1.0, 1.0, 0.0, 1.0, 1.0, 1.0],
        },
        index=stamps.as_unit(peer_unit),
    )

    matched = align_previous_benchmark(asset, peer)
    dropped = align_previous_benchmark(asset, peer.loc[peer["volume"] > 0])

    pd.testing.assert_series_equal(matched, dropped)
    assert matched.index.equals(asset.index)
    np.testing.assert_array_equal(
        matched.to_numpy(), [np.nan, 100.0, 101.0, np.nan, 103.0, 104.0]
    )
