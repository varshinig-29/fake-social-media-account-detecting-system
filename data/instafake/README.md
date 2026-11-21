# Account profile dataset

This folder contains the account-level Instagram Fake/Automated dataset's `fake-v1.0` records, downloaded from the source repository.

- `fakeAccountData.json`: 200 accounts labeled `isFake = 1`
- `realAccountData.json`: 994 accounts labeled `isFake = 0`
- Account fields: follower count, following count, bio length, total media count, profile-picture flag, private-account flag, username digit count, and username length.
- `userMediaCount` is only a count of account media; the dataset does not provide post text or post images for this detection task.

## Source and terms

- Dataset repository: https://github.com/fcakyon/instafake-dataset
- Research paper: Akyon and Kalfaoglu, “Instagram Fake and Automated Account Detection,” https://arxiv.org/abs/1910.03090
- The source repository identifies the dataset license as Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0). Preserve attribution and check the license terms before redistribution or commercial use: https://creativecommons.org/licenses/by-nc/4.0/

The source describes the data as anonymized Instagram user data collected during the second half of 2018. This is a small, older dataset, so a trained model should be presented as a classroom demonstration, not as a reliable way to judge current live accounts.
