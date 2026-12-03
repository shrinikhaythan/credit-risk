# These are immediate, user-facing action plans.
# They deliberately do NOT mention probabilities.



RECOMMENDATIONS = {
    "credit_amount":
        "Reduce your requested credit amount",

    "duration":
        "Reduce your requested repayment duration",

    "installment_commitment":
        "reduce your installment commitment",

    "other_parties":
        "Change your loan support arrangement",

    "other_payment_plans":
        "Change your other payment plans",

    "existing_credits":
        "Reduce your existing credit obligations",
}


VALUE_LABELS = {
    "other_parties": {
        0: "none",
        1: "guarantor",
        2: "co-applicant"
    },

    "other_payment_plans": {
        0: "none",
        1: "bank",
        2: "stores"
    },

    #"installment_commitment": {
    #    1: "1",
    #    2: "2",
     #   3: "3",
     #   4: "4"
   # },

    "existing_credits": {
        1: "1",
        2: "2",
        3: "3",
        4: "4"
    }
}


def format_value(feature, value):

    if feature in VALUE_LABELS:
        try:
            value = int(value)
        except (TypeError, ValueError):
            pass

        return VALUE_LABELS[feature].get(
            value,
            str(value)
        )

    if feature == "credit_amount":
        return f"{float(value):.2f}"

    if feature == "duration":
        return f"{int(value)} months"

    return str(value)


def generate_short_term_goals(results):

    goals = []

    # ============================================================
    # INDIVIDUAL RESULTS
    # ============================================================

    for result in results.get("individual_results", []):

        features = result["features"]

        for feature in features:

            if feature not in RECOMMENDATIONS:
                continue
            if feature=="installment_commitment" :
                continue 

            old_value = result["original_values"][feature]
            new_value = result["new_values"][feature]


            old_value = format_value(feature, old_value)
            new_value = format_value(feature, new_value)

            goal = (
                f"{RECOMMENDATIONS[feature]} "
                f"from {old_value} to {new_value}."
            )

            goals.append(goal)

        for feature in features : 
            if (feature=="installment_commitment") : 
                old_value = result["original_values"][feature]
                new_value = result["new_values"][feature]
                new_value=int(new_value) 
                goal=""
                if(new_value==4) : 
                    goal="to less than 20 percent "
                elif(new_value==3) :
                    goal="to 35 percent or below "
                elif(new_value==2) :
                    goal="to 55 percent or below "

                elif(new_value==1) :
                    goal="to more than 55 percent "

                goal1=(
                    f"{RECOMMENDATIONS[feature]} "
                    f"{goal} . "
                )    
                goals.append(goal1)
                    


    # ============================================================
    # INTERACTION RESULTS
    # ============================================================

    for result in results.get("interaction_results", []):

        features = result["features"]

        # Ignore single-feature results
        if len(features) <= 1:
            continue

        changes = []

        for feature in features:

            if feature not in RECOMMENDATIONS:
                continue
            if ( feature=="installment_commitment") : 
                new_value=result["new_values"][feature]
                new_value=int(new_value)
                goal=""
                if(new_value==4) : 
                            goal="to less than 20 percent "
                elif(new_value==3) :
                            goal="to 35 percent or below "
                elif(new_value==2) :
                            goal="to 55 percent or below "
                
                elif(new_value==1) :
                            goal="to more than 55 percent "
                
                goal1=(
                        f"{RECOMMENDATIONS[feature].lower()} "
                        f"{goal} . "
                                )

                changes.append(
                                goal1
                            )
                continue 
                

                 

            old_value = result["original_values"][feature]
            new_value = result["new_values"][feature]

            old_value = format_value(feature, old_value)
            new_value = format_value(feature, new_value)

            changes.append(
                f"{RECOMMENDATIONS[feature].lower()} "
                f"from {old_value} to {new_value}"
            )

        if changes:

            if len(changes) == 2:

                text = (
                    f"{changes[0]} and {changes[1]}."
                )

            else:

                text = (
                    ", ".join(changes[:-1])
                    + ", and "
                    + changes[-1]
                    + "."
                )

            goals.append(
                "Together, " + text
            )

    return goals