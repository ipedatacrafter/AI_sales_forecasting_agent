# Model card

**Task**: monthly unit sales per SKU, 1-6 months ahead. **Data**: 42 SKUs (EV, IPS, Solar batteries), Jan 2024 - Oct 2026, sales history
only (no prices, promotions or stock). Plans available from Jan 2026.

## Candidates

| Model | Use |
|---|---|
| naive (last month) | Strong at 1 month; the bar every model must beat |
| 3-month average, SES | Smooth noisy SKUs |
| seasonal naive | Same month last year; useful only at 6 months here |
| Holt-Winters (SKU seasonality, needs 24 months) | Seasonal IPS/Solar SKUs at 2-3 months |
| segment-seasonal SES | Seasonal shape from the segment, level from the SKU |
| avg(naive, Holt-Winters) | Combines momentum and seasonality |
| TSB | Intermittent SKUs (rarely wins: demand is growing) |
| Ridge, XGBoost (global, lag/rolling features) | Tested; win only in a few segment/horizon cells |

## Evaluation (walk-forward, last 12 scorable months, Oct 2026 excluded)

Skill vs naive (positive = better), pooled over SKUs:

| Model | 1 month | 3 months | 6 months |
|---|---|---|---|
| avg(naive, Holt-Winters) | +7% | +21% | -5% |
| Holt-Winters | -11% | +15% | -32% |
| seasonal naive | -72% | -14% | +10% |
| XGBoost | -22% | -27% | +2% |
| S&OP / ROFO3 (company plan) | -4% | 0% | - |
| avg(model, plan) blends | +15% to +20% | +12% to +36% | - |

Current champions: at 1 month mostly naive, avg(naive, Holt-Winters) and Ridge (Solar); at 2-3 months mostly avg(naive, Holt-Winters)
and Holt-Winters; at 6 months mostly seasonal naive. Backtest accuracy of the champions, 1 month ahead, Apr-Sep 2026: WAPE 24.7%, bias -3.3%.
Company plans run about +21-27% high; blending the model with the plan was the most accurate option whenever plans existed.

## Uncertainty

80% ranges from backtest error ratios by model, horizon and ABC class (e.g. A-class naive at 1 month: about -36% / +49%).
They describe past error, not guarantees; they widen beyond the tested horizon and for small or new SKUs.

## Limitations

- Only ~2.8 years of history; seasonality rests on two full years. Plans only for 2026. Oct 2026 actuals unconfirmed.
- No causal drivers (price, promotion, stock-outs); zero-sales months may be supply gaps, not demand.
- Per-SKU evidence is ~12 points, so selection leans on segment-level evidence by design.
- Champions and intervals are re-estimated every month; expect them to change as data grows.
