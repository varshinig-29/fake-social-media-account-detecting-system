# Fake Social Media Account Detecting System

A Streamlit student project for screening social-media accounts using profile metadata. **The website name is Fake Social Media Account Detecting System.** The model uses account profile text (username, display name, bio) and structured metadata; it does not classify posts or analyze post text, captions, or images. The Instagram connector fetches only the profile fields requested below, not posts or media.

## What the app does

1. Accepts a handle, account ID, or profile URL and detects its platform.
2. Requests profile data from supported official APIs when credentials are configured.
3. For Instagram, retrieves a connected profile directly or attempts Meta Business Discovery for another eligible public Business/Creator username. It does not fetch arbitrary numeric IDs, personal accounts, or private profiles. Other connectors also follow each platform's API access limits.
4. Analyzes handle/name character patterns and bio wording, and derives follower/following ratio, lifetime posting rate, and an engagement proxy. Missing values stay missing.
5. Provides a manual profile-header fallback when the API cannot return enough fields, plus a CSV scanner.

It never scrapes account pages or bypasses privacy settings. Live access depends on provider APIs, access tokens, account type, scopes, quotas, and API availability. If an account has not authorized the app or cannot be fetched through an official API, the live result is unavailable; a user can enter profile details they can see for a limited manual score.

## Machine-learning data and limits

`generate_data.py` writes 2,000 reproducible synthetic rows to `data/social_accounts.csv` across Instagram, X, Facebook, LinkedIn, TikTok, YouTube, and Reddit. Rows represent 35% established real-pattern examples, 15% new legitimate examples, and 50% fake-pattern examples. The columns include:

`platform`, `username`, `display_name`, `bio_text`, `username_digits_ratio`, `followers_count`, `following_count`, `posts_count`, `account_age_days`, `has_profile_pic`, `bio_length`, `has_external_url`, `is_verified`, `is_private`, and `is_fake`.

`train_model.py` adds `follower_following_ratio`, `posts_per_day`, `engagement_proxy`, name-pattern signals, and bio keyword features. It uses TF-IDF features for the account handle/display name and bio. Privacy status is not itself used as a fake-account signal. The pipeline is evaluated using a stratified 80/20 holdout split, then saved after training on all synthetic rows to `models/fake_detector_pipeline.pkl`.

**The synthetic labels are rules, not ground truth about real accounts.** The accuracy and ROC-AUC shown in the app describe only the synthetic holdout split. They are not real-account performance claims, and the resulting score is not a calibrated probability or proof that a user is genuine or fake. New accounts can be legitimate; a private setting alone is not evidence of fraud. Use the result as a screening aid and have a person review uncertain cases.

## Run locally

Python 3.10 or newer is recommended.

### Windows PowerShell

```powershell
cd path\to\fake-account-detector
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python generate_data.py
python train_model.py
streamlit run app.py
```

The app also creates the CSV and trains a model on first launch if those files do not exist. The sidebar has a **Retrain ML model now** button.

## Configure official API credentials

For local development, copy `.env.example` to `.env` and add the credentials. `.env` is ignored by Git. You can also use `.streamlit/secrets.toml` from `.streamlit/secrets.toml.example`. In Streamlit Community Cloud, add credentials under **App settings → Secrets**. Secrets are read server-side and are never sent to the browser.

| Key | Used for | Notes |
|---|---|---|
| `META_ACCESS_TOKEN` | Instagram Business Discovery and Facebook Pages | A Meta user access token from Facebook Login for Business. Business Discovery needs the supported Instagram and Page permissions enabled for the app and token. |
| `IG_BUSINESS_ACCOUNT_ID` | Instagram Business Discovery | ID of the professional Instagram source account connected to the Facebook Login token. Searches for other accounts are requested through this account. |
| `IG_BUSINESS_USERNAME` / `INSTAGRAM_SEARCH_SOURCE_USERNAME` | Instagram Business Discovery | Source account username. This project expects `__hari__charan__10` and shows that source on the search page. |
| `INSTAGRAM_ACCESS_TOKEN` | The authorized Instagram profile | Instagram Login user token for the connected Business/Creator profile. It can fetch that profile only; it cannot search other accounts. |
| `INSTAGRAM_ACCOUNT_ID` / `INSTAGRAM_USERNAME` | The authorized Instagram profile | ID and exact username returned for the account that authorized the Instagram Login connection. |
| `INSTAGRAM_APP_ID` / `INSTAGRAM_APP_SECRET` | Instagram Login | Private Meta app credentials used only by the server to complete the Instagram OAuth flow. Never expose the secret in source or the browser. |
| `INSTAGRAM_REDIRECT_URI` | Instagram Login | Must exactly match the OAuth redirect URI registered in the Meta app; defaults to the deployed app URL. |
| `META_API_VERSION` | Meta Graph API | Defaults to `v27.0`; set a version supported by your Meta app. |
| `X_BEARER_TOKEN` | X API v2 | User lookup and limited public timeline metadata depend on your X API access level and quota. |
| `YOUTUBE_API_KEY` | YouTube Data API v3 | Used for channel metadata and recent upload timestamps. |
| `REDDIT_ACCESS_TOKEN` | Reddit API | OAuth token with appropriate read access. |
| `REDDIT_USER_AGENT` | Reddit API | Set a descriptive application User-Agent. |

The Instagram search page uses `@__hari__charan__10` as the configured search source and shows that source with each result. For another target, Meta Business Discovery must be configured with the connected professional account and its Facebook Login for Business access. Instagram Login alone reads only the account that signed in. For an eligible public Business/Creator target, Meta may return username, profile name, bio, website, profile picture, follower count, following count, and total media/post count; some fields, especially following count, may be missing. The page lists returned fields and marks unavailable values. The score uses available username/name/bio patterns and profile counts/presence signals. Account age, verified status, private status, post content, captions, and images are not used for live Instagram lookup. Private/personal accounts, age-restricted profiles, invalid usernames, and rate-limited requests return an error or `UNKNOWN`; the app does not scrape or bypass platform restrictions. An arbitrary numeric Instagram ID cannot be resolved through Business Discovery. See [Meta's Business Login for Instagram guide](https://developers.facebook.com/documentation/instagram-platform/instagram-api-with-instagram-login/business-login), [Business Discovery reference](https://developers.facebook.com/documentation/instagram-platform/instagram-graph-api/reference/ig-user/business_discovery), and [Instagram API permissions](https://developers.facebook.com/docs/instagram-platform/instagram-graph-api/reference/ig-user/).

Official API references: [Instagram Business Discovery](https://developers.facebook.com/documentation/instagram-platform/instagram-graph-api/reference/ig-user/business_discovery), [Instagram User fields and API requirements](https://developers.facebook.com/docs/instagram-platform/instagram-graph-api/reference/ig-user/), [Facebook Page reference](https://developers.facebook.com/docs/graph-api/reference/page/), [X user timeline endpoint](https://developer.x.com/en/docs/x-api/tweets/timelines/api-reference/get-users-id-tweets), [YouTube channels API](https://developers.google.com/youtube/v3/docs/channels/list), [YouTube playlist items API](https://developers.google.com/youtube/v3/docs/playlistItems/list), and [Reddit API documentation](https://www.reddit.com/dev/api/).

### Platform coverage

- **Instagram:** Searches for eligible public Business/Creator profiles by username through `@__hari__charan__10` when Meta Business Discovery is configured. Instagram Login alone reads only the signed-in account. Personal/private accounts and arbitrary numeric IDs are not supported. Profile fields only are requested; no posts/media are fetched.
- **Facebook:** Pages, subject to token permissions. Personal profiles are not supported.
- **X:** User profile metadata and a small public timeline sample if the token's access plan allows it. A protected profile's posts are not fetched.
- **YouTube:** Public channel metadata and upload timestamps.
- **Reddit:** OAuth-based public account metadata and a small submitted-post timing sample. Titles/text are ignored.
- **TikTok and LinkedIn:** Listed as platforms in the app and training data, but arbitrary profile lookup is not available through the official profile APIs used here. The app offers manual fallback instead of scraping.

An API may return only a subset of the model fields. The app leaves unavailable values blank for the model imputer and shows coverage so users can see when a score has limited evidence. Facebook, Instagram, X, Reddit, and YouTube can all deny or rate-limit a lookup even when a token is present.

## Deploy to Streamlit Community Cloud

1. Push this project folder to a GitHub repository. Include `app.py`, the Python source files, requirements, and the generated model/data files (or allow the app to create them on startup).
2. Create a new app at [Streamlit Community Cloud](https://share.streamlit.io/) from the repository and choose `app.py` as the entrypoint.
3. Add credentials through the app's **Secrets** settings; never commit actual API tokens.
4. Deploy and check the Streamlit app logs if the selected Python package versions or a platform API permission causes an error.

## Project files

```text
fake-account-detector/
├── .streamlit/
│   └── secrets.toml.example
├── data/
│   └── social_accounts.csv
├── models/
│   └── fake_detector_pipeline.pkl
├── app.py
├── connectors.py
├── generate_data.py
├── train_model.py
├── requirements.txt
└── README.md
```
