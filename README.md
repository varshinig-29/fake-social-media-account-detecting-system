# Fake Social Media Account Detecting System

A Streamlit student project for screening social-media accounts using profile metadata. **The website name is Fake Social Media Account Detecting System.** The model uses account profile text (username, display name, bio) and structured metadata; it does not classify posts or analyze post text, captions, or images. The Instagram connector fetches only the profile fields requested below, not posts or media.

## What the app does

1. Accepts a handle, account ID, or profile URL and detects its platform.
2. Requests profile data from supported official APIs when credentials are configured.
3. For Instagram, retrieves a connected profile or searches another eligible public Business/Creator username through Meta Business Discovery. If `APIFY_API_TOKEN` is configured, an unofficial profile-only Apify actor is used automatically when Meta cannot return the profile. The username is sent to Apify and searches may consume credits. Private profiles are not accessed; posts, captions, and images are not requested.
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
| `META_APP_ID` / `META_APP_SECRET` | In-app Meta Login | Private Meta app credentials, stored only in Streamlit Secrets. OAuth codes are exchanged server-side; users should never enter their Instagram password in the app. |
| `META_REDIRECT_URI` | In-app Meta Login | Must exactly match the redirect URI registered in the Meta app; defaults to the deployed app URL. |
| `META_PAGE_ID` | Meta Page lookup fallback | Optional. Directly reads the known linked Page if Meta's `/me/accounts` response is empty. Defaults to this project's connected Page ID. |
| `META_ACCESS_TOKEN` | Instagram Business Discovery and Facebook Pages | Optional server-managed Facebook user token. The website can instead obtain a session token after Meta Login. |
| `IG_BUSINESS_ACCOUNT_ID` | Instagram Business Discovery | Optional server-managed ID of the professional Instagram source linked to a Facebook Page. In-app Meta Login finds it automatically. |
| `IG_BUSINESS_USERNAME` / `INSTAGRAM_SEARCH_SOURCE_USERNAME` | Instagram Business Discovery | Search source username. This project expects `__hari__charan__10` and checks it after Meta Login. |
| `INSTAGRAM_ACCESS_TOKEN` | The authorized Instagram profile | Instagram Login user token for the connected Business/Creator profile. It can fetch that profile only; it cannot search other accounts. |
| `INSTAGRAM_ACCOUNT_ID` / `INSTAGRAM_USERNAME` | The authorized Instagram profile | ID and exact username returned for the account that authorized the Instagram Login connection. |
| `INSTAGRAM_APP_ID` / `INSTAGRAM_APP_SECRET` | Instagram Login | Private Meta app credentials used only by the server to complete the Instagram OAuth flow. Never expose the secret in source or the browser. |
| `INSTAGRAM_REDIRECT_URI` | Instagram Login | Must exactly match the OAuth redirect URI registered in the Meta app; defaults to the deployed app URL. |
| `APIFY_API_TOKEN` | Optional Instagram public-profile fallback | Server-side Apify token. Only used when Meta lookup fails. Username is sent to Apify; public profile metadata only; may consume credits. Keep it private. |
| `APIFY_INSTAGRAM_ACTOR_ID` | Optional Instagram public-profile fallback | Defaults to `parseforge~instagram-profile-scraper`, a third-party profile-only actor. |
| `META_API_VERSION` | Meta Graph API | Defaults to `v27.0`; set a version supported by your Meta app. |
| `X_BEARER_TOKEN` | X API v2 | User lookup and limited public timeline metadata depend on your X API access level and quota. |
| `YOUTUBE_API_KEY` | YouTube Data API v3 | Used for channel metadata and recent upload timestamps. |
| `REDDIT_ACCESS_TOKEN` | Reddit API | OAuth token with appropriate read access. |
| `REDDIT_USER_AGENT` | Reddit API | Set a descriptive application User-Agent. |

The search page can connect to Meta from inside the website. The user signs in on Meta and grants consent; the app never asks for or receives the Instagram password. In-app Meta Login needs `META_APP_ID`, `META_APP_SECRET`, and `META_LOGIN_CONFIG_ID` in Streamlit Secrets, Facebook Login for Business enabled, and the deployed URL registered as an OAuth redirect URI. Use a **User access token** configuration with the linked Facebook Page and Instagram account assets, and permissions `instagram_basic`, `instagram_manage_insights`, `pages_read_engagement`, and `pages_show_list`. The app uses the session token to find `@__hari__charan__10` linked to a Facebook Page, then searches eligible public Business/Creator usernames through that source. Meta may return username, name, bio, website, profile picture, follower count, following count, and media count; fields can be missing. If Meta cannot return an account, the optional Apify fallback runs only when `APIFY_API_TOKEN` is configured. It sends the username to an unofficial third-party actor and may consume credits. The actor is configured for profile metadata only. Private profiles, posts, captions, and images are not requested. Numeric Instagram IDs cannot be resolved through Meta Business Discovery. See [Meta's Business Discovery reference](https://developers.facebook.com/documentation/instagram-platform/instagram-graph-api/reference/ig-user/business_discovery), [IG User API permissions](https://developers.facebook.com/docs/instagram-platform/instagram-graph-api/reference/ig-user/), [Apify actor](https://apify.com/parseforge/instagram-profile-scraper), and [Apify API docs](https://docs.apify.com/api/v2/act-run-sync-post).

Official API references: [Instagram Business Discovery](https://developers.facebook.com/documentation/instagram-platform/instagram-graph-api/reference/ig-user/business_discovery), [Instagram User fields and API requirements](https://developers.facebook.com/docs/instagram-platform/instagram-graph-api/reference/ig-user/), [Facebook Page reference](https://developers.facebook.com/docs/graph-api/reference/page/), [X user timeline endpoint](https://developer.x.com/en/docs/x-api/tweets/timelines/api-reference/get-users-id-tweets), [YouTube channels API](https://developers.google.com/youtube/v3/docs/channels/list), [YouTube playlist items API](https://developers.google.com/youtube/v3/docs/playlistItems/list), and [Reddit API documentation](https://www.reddit.com/dev/api/).

### Platform coverage

- **Instagram:** Meta Business Discovery searches eligible public Business/Creator profiles by username through `@__hari__charan__10`. If configured, Apify is the automatic fallback for public profile metadata. Private accounts are not accessed, and the username is shared with Apify when fallback runs. This third-party lookup can consume credits and may be unreliable. No posts/media are requested.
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
├── instagram_oauth.py
├── meta_business_oauth.py
├── train_model.py
├── requirements.txt
└── README.md
```
