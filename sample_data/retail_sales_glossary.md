# Retail Sales Data Glossary

## Revenue

Revenue is the total recorded order value in US dollars for an order line. It is calculated as units multiplied by the selling price, before tax. Refunded or cancelled orders are excluded from revenue. The retail_sales dataset has no refund records, so every row counts toward revenue.

## Time periods

Q1 covers 1 January through 31 March. Q2 covers 1 April through 30 June. The latest complete month in this snapshot is June 2024. Phrases such as "last month" should therefore mean June 2024, not today's calendar month.

## Customer segments

Consumer means individual shoppers. Small Business means independent businesses with fewer than 50 employees. Enterprise means organisations with 50 or more employees. Average order value is the mean revenue per order in the selected segment.

## Channels

Online includes orders placed through the web store. Store includes in-person purchases. Channel comparisons should compare total revenue and average order value separately: a channel with more orders can have lower average order value.

## Missing values

The deterministic sample dataset has no missing values. A blank revenue value in an uploaded CSV would be excluded from SUM and AVG calculations.
