# Rock Paper Scissors

A browser game built with Python and Streamlit. You play against the computer, and each round shows both hands facing off with a short animation.

## How to play

1. Click **Rock**, **Paper** or **Scissors**.
2. The computer picks its move at random.
3. The winner is announced:
   - Rock beats Scissors
   - Scissors beats Paper
   - Paper beats Rock
   - The same choice is a tie

The page keeps score and lists your last 5 rounds. **Reset game** starts over. Scores last only for the current browser session, so refreshing the page clears them.

## Run it on your computer

From this folder:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit opens the game in your browser, usually at http://localhost:8501. Press `Ctrl+C` in the terminal to stop it.

## Run the tests

```bash
python -m unittest -v
```

The tests cover all nine move combinations, invalid input, the computer's choice, scoring, the history limit and the reset button.

## How it works

| File | Purpose |
| --- | --- |
| `game.py` | The rules, with no user interface code |
| `app.py` | The Streamlit page: visuals, buttons, score and history |
| `test_app.py` | Tests for the rules and the page |
| `requirements.txt` | The package needed to run the app |

Streamlit reruns `app.py` from top to bottom after every click. The score and history are kept in `st.session_state` so they survive those reruns.

## Deploy to Streamlit Community Cloud

1. Commit this folder and push it to GitHub.
2. Sign in at https://share.streamlit.io with your GitHub account.
3. Create a new app and choose this repository and the `main` branch.
4. Set the main file path to `rock_paper_scissors_app/app.py`.
5. Optionally, pick the Python version under the advanced settings. The app was tested locally on Python 3.14.
6. Click **Deploy**.

## Lessons learnt

- **Check package support for your Python version.** `pip install pygame` failed on Python 3.14 because there was no prebuilt package for it. `pygame-ce` installed without problems.
- **A desktop game is not a web app.** pygame draws in a window on your own computer and does not display in a Streamlit page, so the web version uses buttons, HTML and CSS.
- **Streamlit reruns the whole script.** Ordinary variables reset on every click; `st.session_state` keeps them.
- **Use button callbacks to update state.** `on_click` runs before the rerun, so the score on screen is never one click behind.
- **Animations need a nudge to replay.** The CSS animation names include the round number so each round animates again.
- **Separate rules from the interface.** `decide()` can be tested without starting a web page.
- **Control randomness in tests.** The tests fix the computer's move so each result is predictable.
- **Look at the real page too.** Automated tests check values, not appearance. Playing the game in a browser confirms the visuals.
