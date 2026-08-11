# Security and credential policy

- No credential, token, account ID or private market-data file belongs in this repository.
- cTrader helper scripts read credentials only from environment variables such as `CTRADER_CLIENT_ID`, `CTRADER_CLIENT_SECRET`, `CTRADER_ACCESS_TOKEN` and `CTRADER_ACCOUNT_ID`.
- Never commit `.env` files. If a credential is exposed, revoke/rotate it immediately; deleting it from a later commit is insufficient.
- The repository contains historical-data/query helpers but no order-submission implementation.
- Before publishing changes, run `python scripts/scan_credentials.py` and inspect staged files for large/binary/data artifacts.

Report a security issue privately to the repository owner rather than opening a public issue containing credentials.

