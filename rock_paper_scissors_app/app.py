"""Streamlit front end. Run with: streamlit run app.py"""

import streamlit as st

from game import CHOICES, computer_choice, decide

RESULTS = {
    "win": ("You win!", "#1e8e3e"),
    "lose": ("Computer wins!", "#d93025"),
    "tie": ("It's a tie!", "#b06000"),
}


def new_game():
    st.session_state.score = {"win": 0, "lose": 0, "tie": 0}
    st.session_state.history = []


def play(player):
    computer = computer_choice()
    result = decide(player, computer)
    st.session_state.score[result] += 1
    st.session_state.history.append((player, computer, result))


def show_arena():
    """Draw the two hands facing off, with an animation that replays each round."""
    history = st.session_state.history
    if history:
        player, computer, result = history[-1]
        left, right = CHOICES[player], CHOICES[computer]
        message, colour = RESULTS[result]
        caption = f"You chose {player}. Computer chose {computer}."
    else:
        left = right = CHOICES["Rock"]
        message, colour = "Make your move!", "#5f6368"
        caption = "Pick Rock, Paper or Scissors below."

    # The animation names include the round number so the browser restarts them.
    n = len(history)
    st.html(f"""
    <style>
      .arena {{ display:flex; justify-content:space-around; align-items:center; text-align:center; }}
      .hand {{ font-size:5rem; display:inline-block; }}
      .left {{ animation: left{n} .6s ease-out; }}
      .right {{ animation: right{n} .6s ease-out; }}
      .banner {{ text-align:center; font-size:2rem; font-weight:700; color:{colour};
                 animation: pop{n} .4s ease-out .5s both; }}
      @keyframes left{n} {{ 0% {{transform:translateX(-60px) rotate(-30deg)}}
                           60% {{transform:translateX(15px) rotate(10deg)}}
                           100% {{transform:none}} }}
      @keyframes right{n} {{ 0% {{transform:translateX(60px) rotate(30deg)}}
                            60% {{transform:translateX(-15px) rotate(-10deg)}}
                            100% {{transform:none}} }}
      @keyframes pop{n} {{ from {{opacity:0; transform:scale(.5)}} to {{opacity:1; transform:none}} }}
    </style>
    <div class="arena">
      <div><div class="hand left">{left}</div><div>You</div></div>
      <div style="font-size:1.5rem;font-weight:700;">VS</div>
      <div><div class="hand right">{right}</div><div>Computer</div></div>
    </div>
    <div class="banner">{message}</div>
    <p style="text-align:center">{caption}</p>
    """)


st.set_page_config(page_title="Rock Paper Scissors", page_icon="✊")
st.title("Rock Paper Scissors")

if "score" not in st.session_state:
    new_game()

# Reserve the arena above the buttons; fill it after any click has been handled.
arena = st.container()

# Callbacks run before the script reruns, so everything below shows fresh state.
for column, (name, icon) in zip(st.columns(3), CHOICES.items()):
    column.button(f"{icon} {name}", key=name, on_click=play, args=(name,), width="stretch")

with arena:
    show_arena()

score = st.session_state.score
for column, (label, key) in zip(st.columns(3), [("Wins", "win"), ("Losses", "lose"), ("Ties", "tie")]):
    column.metric(label, score[key])

if st.session_state.history:
    st.subheader("Last 5 rounds")
    st.table(
        [
            {"You": player, "Computer": computer, "Result": RESULTS[result][0]}
            for player, computer, result in reversed(st.session_state.history[-5:])
        ]
    )

st.button("Reset game", on_click=new_game)
