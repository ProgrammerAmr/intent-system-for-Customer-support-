# Intent-to-Category Mapping

All 77 intents are assigned to one of four categories, based on five sampled training messages each. The owner approved it as drafted on 2026-12-19, after reviewing 10 messages for each of the 16 intents marked **Check**. Those labels were drafted by a tool, then reviewed and corrected by the owner.

The categories describe why someone writes. They are separate from the six support teams, which describe who answers.

## Definitions

Apply the rules in this order and stop at the first match.

| Order | Category | Rule | Intents |
| --: | --- | --- | --: |
| 1 | Security | The message reports possible unauthorised use, or loss of a card or phone | 6 |
| 2 | Fees & amounts | The main subject is a fee, a rate, or a wrong amount of money | 12 |
| 3 | Failure or delay | Something the customer expected to work or arrive has not | 23 |
| 4 | Information & requests | The customer wants to know, set up, change or cancel something | 36 |

An intent gets one category even when some of its messages would fit another. Categories are assigned to intents, not to individual messages.

## Security (6)

| Intent | Reason | Status |
| --- | --- | --- |
| `card_payment_not_recognised` | Reports a payment they did not make | Draft |
| `cash_withdrawal_not_recognised` | Reports a withdrawal they did not make | Draft |
| `compromised_card` | Suspects someone else is using the card | Draft |
| `direct_debit_payment_not_recognised` | Reports a debit they did not approve | Draft |
| `lost_or_stolen_card` | Card is lost or stolen | Draft |
| `lost_or_stolen_phone` | Phone lost or stolen; some simply left it somewhere | **Check** |

## Fees & amounts (12)

| Intent | Reason | Status |
| --- | --- | --- |
| `card_payment_fee_charged` | Questions a fee on a card payment | Draft |
| `card_payment_wrong_exchange_rate` | Disputes the rate on a purchase | Draft |
| `cash_withdrawal_charge` | Questions a fee on a withdrawal | Draft |
| `exchange_charge` | Asks what exchanging currency costs | Draft |
| `exchange_rate` | Asks about rates; a question, not a complaint | **Check** |
| `extra_charge_on_statement` | Questions an unexpected small charge | Draft |
| `top_up_by_bank_transfer_charge` | Asks about fees for transfer top-ups | Draft |
| `top_up_by_card_charge` | Asks about fees for card top-ups | Draft |
| `transaction_charged_twice` | Reports being charged twice | Draft |
| `transfer_fee_charged` | Questions a fee on a transfer | Draft |
| `wrong_amount_of_cash_received` | Got less cash than requested; also a machine failure | **Check** |
| `wrong_exchange_rate_for_cash_withdrawal` | Disputes the rate on a withdrawal | Draft |

## Failure or delay (23)

| Intent | Reason | Status |
| --- | --- | --- |
| `balance_not_updated_after_bank_transfer` | Transferred money has not appeared | Draft |
| `balance_not_updated_after_cheque_or_cash_deposit` | Deposit has not appeared | Draft |
| `beneficiary_not_allowed` | Adding or paying a recipient is blocked | Draft |
| `card_arrival` | New card has not arrived; some only ask for tracking | **Check** |
| `card_not_working` | Card does not work or is broken | Draft |
| `card_swallowed` | Machine kept the card | Draft |
| `contactless_not_working` | Contactless fails; only 35 messages, some unrelated | **Check** |
| `declined_card_payment` | Card payment was declined | Draft |
| `declined_cash_withdrawal` | Withdrawal was declined | Draft |
| `declined_transfer` | Transfer was declined | Draft |
| `failed_transfer` | Transfer did not go through | Draft |
| `pending_card_payment` | Payment is stuck as pending | Draft |
| `pending_cash_withdrawal` | Withdrawal is stuck as pending | Draft |
| `pending_top_up` | Top-up is stuck as pending | Draft |
| `pending_transfer` | Transfer is stuck as pending | Draft |
| `pin_blocked` | PIN is blocked; often asks how to unblock it | **Check** |
| `Refund_not_showing_up` | Expected refund has not appeared | Draft |
| `reverted_card_payment?` | Payment was reversed or cancelled | Draft |
| `top_up_failed` | Top-up did not work | Draft |
| `top_up_reverted` | Top-up was returned or cancelled | Draft |
| `transfer_not_received_by_recipient` | Recipient has not received the money | Draft |
| `unable_to_verify_identity` | Identity check does not succeed | Draft |
| `virtual_card_not_working` | Virtual card does not work | Draft |

## Information & requests (36)

| Intent | Reason | Status |
| --- | --- | --- |
| `activate_my_card` | Asks how to activate a card | Draft |
| `age_limit` | Asks who may open an account | Draft |
| `apple_pay_or_google_pay` | Asks about mobile pay; some report that it fails | **Check** |
| `atm_support` | Asks which machines accept the card | Draft |
| `automatic_top_up` | Asks how automatic top-up works | Draft |
| `cancel_transfer` | Requests a cancellation, often after a mistake | **Check** |
| `card_about_to_expire` | Asks how to replace an expiring card | Draft |
| `card_acceptance` | Asks where the card works | Draft |
| `card_delivery_estimate` | Asks about delivery time before a delay occurs | Draft |
| `card_linking` | Asks how to add or reactivate a card | Draft |
| `change_pin` | Asks how to change the PIN | Draft |
| `country_support` | Asks which countries are served | Draft |
| `disposable_card_limits` | Asks about usage limits, not money charged | Draft |
| `edit_personal_details` | Requests a change of details | Draft |
| `exchange_via_app` | Asks whether the app can exchange currency | Draft |
| `fiat_currency_support` | Asks which currencies can be held | Draft |
| `get_disposable_virtual_card` | Asks how to get a disposable card | Draft |
| `get_physical_card` | Sampled messages ask where to find the PIN | **Check** |
| `getting_spare_card` | Asks for an additional card; some ask its cost | Draft |
| `getting_virtual_card` | Asks for a virtual card; some say it never came | **Check** |
| `order_physical_card` | Asks how to order a card | Draft |
| `passcode_forgotten` | Requests a reset; the customer is also locked out | **Check** |
| `receiving_money` | Asks how to receive pay or transfers | Draft |
| `request_refund` | Requests a refund | Draft |
| `supported_cards_and_currencies` | Asks how money can be added | Draft |
| `terminate_account` | Requests closure; some are complaints | **Check** |
| `top_up_by_cash_or_cheque` | Asks whether cash or cheques are accepted | Draft |
| `top_up_limits` | Asks about maximum amounts, not money charged | Draft |
| `topping_up_by_card` | Asks how to top up; some report missing money | **Check** |
| `transfer_into_account` | Asks how to transfer money in | Draft |
| `transfer_timing` | Asks how long a transfer takes before a delay occurs | Draft |
| `verify_my_identity` | Asks how the identity check works | Draft |
| `verify_source_of_funds` | Asks where money came from or how to prove it | **Check** |
| `verify_top_up` | Asks about the code; some cannot find it | **Check** |
| `visa_or_mastercard` | Asks which card type is offered | Draft |
| `why_verify_identity` | Asks why the check is needed; some refuse or fail it | **Check** |

## How to approve the mapping

1. Read 10 random training messages for each intent marked Check. Draft intents are not read again. This smaller sample was the owner's choice, for time reasons.
2. Keep the category if at least 70% of those messages fit its rule.
3. Below 70%, change the category or record the intent as mixed.
4. Recalculate every category result with the Check intents removed. If a finding disappears, it depends on the mapping and is not reported as a pattern.
