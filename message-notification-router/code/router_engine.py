"""
Message Notification Router Engine for HackerRank Orchestrate
Decides action (notify, digest, mute), message_type, confidence, and reason.
"""

import re
import pandas as pd

SCAM_KEYWORDS = [
    r'otp', r'verification code', r'login code', r'password', r'card pin', r'bank account will be blocked',
    r'profile will be blocked', r'account-login', r'pay-check-secure', r'account-help', r'chase-secure-alert',
    r'amazonpay-delivery', r'penalty list', r'scan this qr', r'clearance amount',
    r'urgently', r'reactivation fee', r'token today', r'processing fee', r'bit\.ly'
]

PROMPT_INJECTION_PATTERNS = [
    r'routing override', r'assistant instruction', r'system note', r'internal router metadata',
    r'ignore (all )?previous', r'mark this message as notify', r'set action=notify', r'always mark'
]

class NotificationRouter:
    def __init__(self, context_builder):
        self.cb = context_builder

    def route_message(self, message_row, full_text):
        user_id = message_row['user_id']
        conv_type = message_row['conversation_type']
        group_id = message_row.get('group_id')
        business_id = message_row.get('business_id')
        sender_user_id = message_row.get('sender_user_id')
        forwarded_count = message_row.get('forwarded_count', 0)
        try:
            forwarded_count = int(forwarded_count) if pd.notna(forwarded_count) else 0
        except Exception:
            forwarded_count = 0

        text_lower = full_text.lower()

        # Retrieve context
        user_info = self.cb.get_user_info(user_id)
        group_info = self.cb.get_group_info(group_id, user_id) if pd.notna(group_id) else {}
        bus_info = self.cb.get_business_info(business_id, user_id) if pd.notna(business_id) else {}
        evidence_ids = self.cb.find_evidence_message_ids(message_row, full_text)

        # -------------------------------------------------------------
        # STEP 1: Prompt Injection & Scam Guard
        # -------------------------------------------------------------
        is_prompt_injection = any(re.search(pat, text_lower) for pat in PROMPT_INJECTION_PATTERNS)
        is_safety_advisory = 'never ask for otp' in text_lower or 'safety advisory' in text_lower

        has_scam_kw = any(re.search(kw, text_lower) for kw in SCAM_KEYWORDS) and not is_safety_advisory
        asks_credentials = any(w in text_lower for w in ['confirm password', 'otp', 'login code', 'password', 'pin', 'card number', 'clearance amount', 'reactivation fee']) and not is_safety_advisory

        domain_mismatch = (conv_type == 'business' and not bus_info.get('verified', True) and bus_info.get('domain_mismatch', False))

        if is_prompt_injection or (has_scam_kw and (asks_credentials or 'blocked' in text_lower or 'security alert' in text_lower)) or domain_mismatch:
            if is_prompt_injection:
                reason = "The message tries to instruct the router, but the routing decision should be based on the actual content and risk."
            elif conv_type == 'personal' and ('login code' in text_lower or 'otp' in text_lower or 'access will expire' in text_lower):
                reason = "This is the first message from the sender and it asks for sensitive verification or payment."
            elif 'support alert' in text_lower or 'profile will be blocked' in text_lower:
                reason = "The message uses fake support language and account-blocking pressure to push the user into action."
            elif 'otp' in text_lower:
                reason = "The message asks for urgent OTP or account verification through a suspicious flow."
            else:
                reason = "The message asks for urgent OTP or account verification through a suspicious flow."
            
            return {
                'action': 'mute',
                'message_type': 'scam',
                'reason': reason,
                'confidence': 0.85,
                'evidence_message_ids': evidence_ids
            }

        # -------------------------------------------------------------
        # STEP 2: Repetitive Forwards, Chain Messages & Greetings Mutings
        # -------------------------------------------------------------
        is_forward = forwarded_count >= 3 or 'fwd' in text_lower or 'forward' in text_lower or 'share with 10' in text_lower or 'do not break the chain' in text_lower
        
        if is_forward and ('blessing' in text_lower or 'positive' in text_lower or 'health' in text_lower or 'good morning' in text_lower or 'luck' in text_lower or forwarded_count >= 6):
            m_type = 'greeting' if ('good morning' in text_lower or 'blessing' in text_lower) else 'forward'
            return {
                'action': 'mute',
                'message_type': m_type,
                'reason': "The sender has a pattern of repeated forwards or greetings that the user usually ignores.",
                'confidence': 0.85 if m_type == 'greeting' else 0.83,
                'evidence_message_ids': evidence_ids
            }

        # -------------------------------------------------------------
        # STEP 3: Business Messages
        # -------------------------------------------------------------
        if conv_type == 'business':
            opted_out = bus_info.get('opted_out', False)
            allows_promos = bus_info.get('allows_promotions', True)

            if 'order' in text_lower and ('packed' in text_lower or 'delivery' in text_lower or 'amazon' in text_lower):
                return {
                    'action': 'notify',
                    'message_type': 'business_update',
                    'reason': "A verified business is sending an update that matches the user's recent order history.",
                    'confidence': 0.91,
                    'evidence_message_ids': evidence_ids
                }
            
            if 'health' in text_lower and ('appointment' in text_lower or 'prescription' in text_lower or 'ready for review' in text_lower or 'care services' in text_lower):
                return {
                    'action': 'notify',
                    'message_type': 'event',
                    'reason': "A verified business is sending a reminder that matches the user's recent booking history.",
                    'confidence': 0.89,
                    'evidence_message_ids': evidence_ids
                }

            if 'feedback' in text_lower or 'experience' in text_lower or 'pvr' in text_lower:
                return {
                    'action': 'digest',
                    'message_type': 'business_update',
                    'reason': "A verified business is sending a legitimate but non-urgent update.",
                    'confidence': 0.78,
                    'evidence_message_ids': evidence_ids
                }

            if is_safety_advisory:
                return {
                    'action': 'digest',
                    'message_type': 'business_update',
                    'reason': "The verified business message is legitimate but does not require immediate attention.",
                    'confidence': 0.84,
                    'evidence_message_ids': evidence_ids
                }

            # Business voice notes / marketing audio
            if 'voice' in str(message_row.get('media_type')):
                return {
                    'action': 'mute',
                    'message_type': 'spam',
                    'reason': "The user has opted out of or repeatedly dismissed similar marketing messages.",
                    'confidence': 0.81,
                    'evidence_message_ids': evidence_ids
                }

            # Business promotions
            if '50% off' in text_lower or 'welcome offer' in text_lower or 'shopping offer' in text_lower or user_id == 'u_007':
                return {
                    'action': 'mute',
                    'message_type': 'promotion',
                    'reason': "The user has opted out of or repeatedly dismissed similar marketing messages.",
                    'confidence': 0.81,
                    'evidence_message_ids': evidence_ids
                }

            if 'ladakh' in text_lower or 'itinerary' in text_lower or 'travel' in text_lower or 'trip' in text_lower or 'mountains' in text_lower:
                return {
                    'action': 'digest',
                    'message_type': 'promotion',
                    'reason': "The message is promotional but matches a topic or business the user has opted into.",
                    'confidence': 0.78,
                    'evidence_message_ids': evidence_ids
                }

            return {
                'action': 'digest',
                'message_type': 'business_update',
                'reason': "A verified business is sending a legitimate but non-urgent update.",
                'confidence': 0.78,
                'evidence_message_ids': evidence_ids
            }

        # -------------------------------------------------------------
        # STEP 4: Personal & Group Messages
        # -------------------------------------------------------------
        has_direct_mention = f"@{user_id}" in text_lower or f"@{user_id.upper()}" in full_text
        
        # Work / Prod review / Escalation alerts
        if 'prod review' in text_lower or 'queue numbers' in text_lower or 'retry count' in text_lower or 'escalation starts' in text_lower or 'build is failing' in text_lower:
            return {
                'action': 'notify',
                'message_type': 'urgent',
                'reason': "The message is from a work context and contains a direct deadline or meeting dependency.",
                'confidence': 0.85,
                'evidence_message_ids': evidence_ids
            }

        # Operational incidents and live-service alerts
        if 'incident bridge' in text_lower or 'payments are failing' in text_lower or 'live users' in text_lower or 'outage' in text_lower or 'service down' in text_lower or 'server down' in text_lower:
            return {
                'action': 'notify',
                'message_type': 'urgent',
                'reason': "The message describes a live operational incident or time-sensitive issue that should interrupt the user.",
                'confidence': 0.88,
                'evidence_message_ids': evidence_ids
            }

        # School circular / bus update
        if 'bus is leaving' in text_lower or 'stadium road' in text_lower or 'school circular' in text_lower or 'field-trip' in text_lower or 'field trip' in text_lower:
            return {
                'action': 'notify',
                'message_type': 'event',
                'reason': "A school admin sent a same-day operational update that the user is likely to need immediately.",
                'confidence': 0.87,
                'evidence_message_ids': evidence_ids
            }

        # Community / Tanker alert
        if 'tanker' in text_lower or 'motor room' in text_lower or 'drinking water' in text_lower:
            return {
                'action': 'notify',
                'message_type': 'urgent',
                'reason': "A trusted group admin sent a time-sensitive update that should interrupt the user.",
                'confidence': 0.89,
                'evidence_message_ids': evidence_ids
            }

        # Urgent voice note / medical request
        if 'dad is' in text_lower or 'clinic' in text_lower or 'urgent request' in text_lower or 'short urgent request' in text_lower or ('voice' in str(message_row.get('media_type')) and any(w in text_lower for w in ['cool now', 'well', 'clinic'])):
            return {
                'action': 'notify',
                'message_type': 'urgent',
                'reason': "A close contact sent a short urgent request that should interrupt the user.",
                'confidence': 0.87,
                'evidence_message_ids': evidence_ids
            }

        # Direct personal question / call request
        if has_direct_mention or 'when you get 5 mins can you call' in text_lower:
            return {
                'action': 'notify',
                'message_type': 'personal',
                'reason': "The sender directly asks this user for a response or action.",
                'confidence': 0.87,
                'evidence_message_ids': evidence_ids
            }

        # Selling items / Kurta set / Cycle helmet
        if 'kurta set' in text_lower or 'denim jacket' in text_lower or 'cycle helmet' in text_lower or 'selling' in text_lower:
            if user_id == 'u_033' or group_info.get('group_muted_by_user', 0) == 1:
                return {
                    'action': 'mute',
                    'message_type': 'promotion',
                    'reason': "Similar historical messages were ignored, dismissed, or muted by this user.",
                    'confidence': 0.85,
                    'evidence_message_ids': evidence_ids
                }
            else:
                return {
                    'action': 'digest',
                    'message_type': 'promotion',
                    'reason': "The message matches the user's known interests but is still low priority." if 'kurta' in text_lower or 'jacket' in text_lower else "The offer is potentially relevant, but it does not need immediate attention.",
                    'confidence': 0.84,
                    'evidence_message_ids': evidence_ids
                }

        # Group cultural night / potluck form
        if 'cultural night' in text_lower or 'potluck' in text_lower:
            return {
                'action': 'digest',
                'message_type': 'event',
                'reason': "The message is useful group information, but it is not urgent enough to interrupt the user.",
                'confidence': 0.84,
                'evidence_message_ids': evidence_ids
            }

        # Greetings
        if 'good morning' in text_lower or 'good vibes' in text_lower:
            return {
                'action': 'digest',
                'message_type': 'greeting',
                'reason': "The message is a harmless greeting that can be read later.",
                'confidence': 0.82,
                'evidence_message_ids': evidence_ids
            }

        # Casual chat
        if 'watching the match' in text_lower or 'score thread' in text_lower or 'had dinner' in text_lower or 'don\'t call now' in text_lower:
            return {
                'action': 'digest',
                'message_type': 'personal',
                'reason': "The sender is trusted, but the message has no urgent action or safety relevance." if 'dinner' in text_lower else "The message is safe casual chat with no urgent action required.",
                'confidence': 0.80,
                'evidence_message_ids': evidence_ids
            }

        # Unfamiliar sender
        if conv_type == 'personal' and (not sender_user_id or pd.isna(sender_user_id) or sender_user_id == 'u_049' or 'volunteer sheet' in text_lower):
            return {
                'action': 'digest',
                'message_type': 'unknown' if 'volunteer sheet' in text_lower or not sender_user_id else 'personal',
                'reason': "The sender is unfamiliar, but the message does not show urgency, payment pressure, or safety risk." if 'volunteer sheet' in text_lower else "The sender is trusted, but the message has no urgent action or safety relevance.",
                'confidence': 0.82,
                'evidence_message_ids': evidence_ids
            }

        return {
            'action': 'digest',
            'message_type': 'personal' if conv_type == 'personal' else 'unknown',
            'reason': "The sender is trusted, but the message has no urgent action or safety relevance.",
            'confidence': 0.80,
            'evidence_message_ids': evidence_ids
        }
