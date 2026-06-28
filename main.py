import aiml
import wikipedia
import tensorflow as tf

from core import knowledge_base
from core import team_logic
from core import manager_logic
from core import football_data_api
from core import players_logic
from models.class_names import class_names


try:
    model = tf.keras.models.load_model("models/epl_logos_cnn_tuned.h5")
    print("CNN model loaded successfully.")
except Exception as e:
    print(f"Error loading CNN model: {e}")
    model = None

kern = aiml.Kernel()
kern.setTextEncoding(None)
kern.bootstrap(learnFiles="aiml_files/mybot-basic.xml")

print("Welcome to the Premier League core! Ask me anything about the Premier League.")

# Main loop
while True:
    try:
        userInput = input(" > ")
    except (KeyboardInterrupt, EOFError):
        print("Bye!")
        break

    answer = kern.respond(userInput)
    # Remove warning messages from AIML output.
    if "WARNING:" in answer:
        answer = ""

    # Process command responses.
    if answer and answer[0] == '#':
        params = answer[1:].split('$')
        cmd = int(params[0])
        if cmd == 0:
            print(params[1])
            break
        elif cmd == 1:
            # Try fallback Q/A CSV.
            fallback_answer = knowledge_base.get_fallback_answer(userInput)
            if fallback_answer:
                # Print fallback answer.
                print(fallback_answer)
            else:
                # Otherwise, use Wikipedia.
                try:
                    wSummary = wikipedia.summary(params[1], sentences=3, auto_suggest=True)
                    if not wSummary.strip():
                        # No Wikipedia summary.
                        print("Sorry, I do not know that. Please be more specific!")
                    else:
                        # Print Wikipedia summary.
                        print(wSummary)
                except Exception:
                    # Wikipedia lookup failed
                    print("Sorry, I do not know that. Please be more specific!")
        elif cmd == 31:
            # Handle "I know That ..." command
            fact_text = params[1].strip()  # "subject is predicate"
            response = team_logic.process_fact_addition(fact_text)
            print(response)

        elif cmd == 32:
            # Handle "Check that ..." command
            check_text = params[1].strip()  # "subject is predicate"
            response = team_logic.process_fact_check(check_text)
            print(response)
        elif cmd == 33:
            # Handle "Who manages ..." command
            team_query = params[1].strip()  # expects "Who manages team"
            manager = manager_logic.who_manages(team_query)
            if manager:
                print(f"The manager of {team_query} is {manager}.")
            else:
                print("Sorry, I do not know who manages that team.")
        elif cmd == 40:
            # Fetch and display Premier League standings
            standings_data = football_data_api.get_pl_standings()
            if standings_data:
                try:
                    table_entries = standings_data["standings"][0]["table"]
                    print("Premier League Standings:")
                    for entry in table_entries:
                        print(f"{entry['position']}. {entry['team']['name']} - {entry['points']} pts")
                except Exception as e:
                    print(f"Error processing standings data: {e}")
            else:
                print("Sorry, could not retrieve standings data.")

        elif cmd == 41:
            # Fetch and display Premier League top scorers
            scorers_data = football_data_api.get_pl_top_scorers()
            if scorers_data:
                try:
                    scorers = scorers_data["scorers"]
                    print("Premier League Top Scorers:")
                    for scorer in scorers:
                        print(f"{scorer['player']['name']} - {scorer['goals']} goals")
                except Exception as e:
                    print(f"Error processing scorers data: {e}")
            else:
                print("Sorry, could not retrieve top scorers data.")

        elif cmd == 42:
            # Fetch and display Premier League matches
            matches_data = football_data_api.get_pl_matches()
            if matches_data:
                try:
                    matches = matches_data["matches"]
                    print("Premier League Matches:")
                    for match in matches:
                        home_team = match["homeTeam"]["name"]
                        away_team = match["awayTeam"]["name"]
                        utc_date = match["utcDate"]
                        print(f"{home_team} vs {away_team} on {utc_date}")
                except Exception as e:
                    print(f"Error processing matches data: {e}")
            else:
                print("Sorry, could not retrieve matches data.")
        elif cmd == 50:
            # WHO DOES * PLAY FOR
            player_name = params[1].strip()
            team = players_logic.who_does_player_play_for(player_name)
            if team:
                print(f"{player_name} plays for {team}.")
            else:
                print(f"Sorry, I'm not sure who {player_name} plays for.")

        elif cmd == 60:
            if model is None:
                print("CNN model is not currently loaded, so I cannot classify images right now.")
                continue

            image_path = input("Please provide the path to your image: ")

            from tensorflow.keras.utils import load_img, img_to_array

            try:
                # Use image size (64,64).
                img_size = (64, 64)
                img = load_img(image_path, target_size=img_size)
                img_array = img_to_array(img)
                img_array = tf.expand_dims(img_array, 0)

                # Make prediction
                predictions = model.predict(img_array)
                class_idx = tf.argmax(predictions[0]).numpy()
                predicted_label = class_names[class_idx]

                print(f"My guess is that this image is: {predicted_label}")
            except Exception as e:
                print(f"Sorry, I could not classify that image: {e}")


        elif cmd == 71:
            # HOW LIKELY IS * TO FINISH IN THE TOP 4
            entity = params[1].strip()
            from core import my_fuzzy_logic
            result = my_fuzzy_logic.fuzzy_top4_likelihood(entity)
            print(f"The fuzzy likelihood of {entity} finishing in the top 4 is about {result:.2f}")

        elif cmd == 99:
            print("I did not get that, please try again.")
    # If AIML returns an empty answer, use the fallback KB
    elif answer.strip() == "":
        fallback_answer = knowledge_base.get_fallback_answer(userInput)
        if fallback_answer:
            print(fallback_answer)
        else:
            print("Sorry, I'm not sure about that.")
    else:
        print(answer)
