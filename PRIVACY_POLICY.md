# Privacy Policy

Last updated: 23 November 2026

This student project screens social-media account profile information and returns an educational risk score. The score can be wrong and is not proof that an account or person is fake.

## Information processed

The app processes the username, profile URL, or account ID entered by a user. When an official platform API is connected, the app may receive profile fields made available by that API, such as username, display name, bio, website, profile-picture URL, and follower, following, or media counts.

Instagram's official API lookup is limited to eligible public Business or Creator profiles. If the app owner configures the optional Apify fallback, the searched username is also sent to Apify, an unofficial third-party provider, which may return public profile metadata. This may consume the app owner's Apify credits. Private profiles are not accessed. The app does not request or analyze Instagram posts, captions, or images. The app never asks for an Instagram password.

Users may enter profile details manually or upload a CSV for scoring. Do not enter passwords or information you do not have permission to use.

## How information is used

Information is used to request available profile metadata and calculate the displayed screening score. A live lookup sends the requested account identifier to the selected platform API. When the optional Apify fallback is enabled and Meta cannot return an Instagram profile, the username is sent to Apify to fetch public profile metadata. The app runs on Streamlit hosting, which processes information needed to provide the service.

The app does not sell profile data or use it for advertising. Meta login uses OAuth. The authorized token is held in the active app session for permitted API requests. This project does not intentionally save tokens, searches, uploaded CSVs, or results to a permanent database or file. Streamlit and platform providers may process technical or security logs under their own policies.

## Retention and choices

Search inputs, temporary results, and uploaded CSV contents are used in the active app session and are not intentionally saved by this project after the session ends. Public Apify lookup results may be cached in server memory to reduce repeat calls. Apify and platform providers may retain or log information under their own policies. A downloaded CSV is saved on the user's device; the user can delete it there.

To revoke Meta access, remove this app under Facebook Settings → Business Integrations. See the [data deletion instructions](https://fake-social-media-account-detecting-system.streamlit.app/?page=data-deletion).

## Limits and contact

The model uses synthetic classroom training data. Results may be wrong or incomplete. Do not use them as proof or as the sole basis for decisions about a person.

For privacy questions, contact the project maintainer through the course project channel.
