FEEDSTOCK_PROMPT3 = """
Please identify the polymer(s) or plastic feedstock(s) associated
with a {property} value of {property_value}.

Return only the polymer or feedstock name(s), separated by semicolons.
Do not return catalysts, supports, or other materials.

If the feedstock associated with this specific value cannot be
identified from the passage, return "None".

Do not use a full sentence. Base your answer only on the following passage:
"""


def apply_catminer_prompts():
    """
    Apply the custom feedstock prompt to CatMiner's prompt3.
    """

    import catmining.prompts as prompts
    import catmining.multiturn as multiturn

    prompts.prompt3 = FEEDSTOCK_PROMPT3
    multiturn.prompt3 = FEEDSTOCK_PROMPT3