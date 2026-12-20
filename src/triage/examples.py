"""The example messages Try a Message offers.

They live here, not in the screen file, so that a test can check each status
with the real model and notice when a later change flips one. They are not
rules, so they are not in ``policy.toml``.
"""

EXAMPLES = (
    # The four examples of the product contract.
    "Why is my transfer still pending?",
    "My card was stolen and I also want to change my address",
    "I want to freeze my card.",
    "What's the weather?",
    # An unsupported request.
    "Can I get a mortgage through your app?",
    # Urgent from the security score: no wording rule matches it.
    "There is a cash withdrawal on my account that wasn't me.",
)
