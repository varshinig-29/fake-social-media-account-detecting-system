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

For local development, create `.streamlit/secrets.toml` from `.streamlit/secrets.toml.example`. Keep the real secrets file out of version control. In Streamlit Community Cloud, add the same keys under **App settings → Secrets**. Alternatively, use the sidebar password inputs for session-only use. A value entered in the running app takes precedence over the corresponding secret.

| Key | Used for | Notes |
|---|---|---|
| `INSTAGRAM_APP_ID` | Instagram Unified Login | Meta App ID. |
| `INSTAGRAM_APP_SECRET` | Instagram Unified Login | Kept server-side; required to exchange the login code. Never commit it. |
| `INSTAGRAM_CONFIG_ID` | Instagram Unified Login | Configuration ID created in Meta's Facebook Login for Business dashboard. This project uses the custom configuration with only `instagram_basic`. |
| `INSTAGRAM_REDIRECT_URI` | Instagram Unified Login | Must exactly match the HTTPS callback registered in Meta. For Streamlit Cloud, use the deployed `https://...streamlit.app/` URL. |
| `INSTAGRAM_API_VERSION` | Instagram Unified Login | Defaults to `v27.0`. |
| `META_ACCESS_TOKEN` | Facebook Pages only | Not used for Instagram. Requires Meta permissions for the requested Page. |
| `META_API_VERSION` | Facebook Graph API | Defaults to `v21.0`; use a version supported by your app. |
| `X_BEARER_TOKEN` | X API v2 | User lookup and limited public timeline metadata depend on your X API access level and quota. |
| `YOUTUBE_API_KEY` | YouTube Data API v3 | Used for channel metadata and recent upload timestamps. |
| `REDDIT_ACCESS_TOKEN` | Reddit API | OAuth token with appropriate read access. |
| `REDDIT_USER_AGENT` | Reddit API | Set a descriptive application User-Agent. |

To enable Instagram, the current login connects a professional account shared with the app. The redirect URL must be HTTPS and match Meta exactly. For searching a different account by username, the connector attempts Meta's official Business Discovery edge, which returns profile fields for eligible Business/Creator accounts only. Meta documents Business Discovery on the Instagram API with Facebook Login; its IG User requirements list `instagram_basic` and `pages_read_engagement`. The present basic-only Unified Login configuration may therefore reject that search. I have not expanded the app's requested permissions. If Meta rejects a lookup, the app reports it as unavailable instead of scraping Instagram. Numeric IDs can only be checked when they identify an account connected to this app; use `@username` or the profile URL for Business Discovery. Posts, captions, and media are never requested. See [Meta's IG User and Business Discovery reference](https://developers.facebook.com/docs/instagram-platform/instagram-graph-api/reference/ig-user/v21.0/) and [Unified Login permissions](https://developers.facebook.com/documentation/instagram-platform/instagram-api-with-unified-login/permissions).

Official API references: [Instagram API with Unified Login](https://developers.facebook.com/documentation/instagram-platform/instagram-api-with-unified-login/), [Instagram User fields](https://developers.facebook.com/docs/instagram-platform/instagram-graph-api/reference/ig-user/), [Facebook Page reference](https://developers.facebook.com/docs/graph-api/reference/page/), [X user timeline endpoint](https://developer.x.com/en/docs/x-api/tweets/timelines/api-reference/get-users-id-tweets), [YouTube channels API](https://developers.google.com/youtube/v3/docs/channels/list), [YouTube playlist items API](https://developers.google.com/youtube/v3/docs/playlistItems/list), and [Reddit API documentation](https://www.reddit.com/dev/api/).

### Platform coverage

- **Instagram:** Connected professional profiles are fetched directly. Other eligible public Business/Creator accounts are looked up by username through Business Discovery if Meta permissions and login type allow it. Personal/private accounts and arbitrary unconnected numeric IDs are not supported by this official lookup. Profile fields only are requested; no posts/media are fetched.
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
