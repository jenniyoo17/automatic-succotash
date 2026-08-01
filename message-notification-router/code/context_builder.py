"""
Context Builder Module for HackerRank Orchestrate
Aggregates user, group, business, and historical context into rich features for routing decisions.
"""

import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class ContextBuilder:
    def __init__(self, dataset_dir):
        self.dataset_dir = dataset_dir
        self.users = pd.read_csv(os.path.join(dataset_dir, "users.csv"))
        self.groups = pd.read_csv(os.path.join(dataset_dir, "groups.csv"))
        self.group_members = pd.read_csv(os.path.join(dataset_dir, "group_members.csv"))
        self.business_accounts = pd.read_csv(os.path.join(dataset_dir, "business_accounts.csv"))
        self.user_business_history = pd.read_csv(os.path.join(dataset_dir, "user_business_history.csv"))
        self.message_history = pd.read_csv(os.path.join(dataset_dir, "message_history.csv"))
        self.message_events = pd.read_csv(os.path.join(dataset_dir, "message_events.csv"))

        self._init_history_tfidf()

    def _init_history_tfidf(self):
        """Build TF-IDF matrix over message history text for semantic retrieval."""
        self.history_texts = self.message_history['message_text'].fillna('').tolist()
        self.vectorizer = TfidfVectorizer(stop_words='english', lowercase=True, ngram_range=(1,2), max_features=5000)
        if self.history_texts:
            self.history_tfidf = self.vectorizer.fit_transform(self.history_texts)
        else:
            self.history_tfidf = None

    def get_user_info(self, user_id):
        u = self.users[self.users['user_id'] == user_id]
        if len(u) > 0:
            return u.iloc[0].to_dict()
        return {}

    def get_group_info(self, group_id, user_id):
        info = {}
        g = self.groups[self.groups['group_id'] == group_id]
        if len(g) > 0:
            info['group_name'] = g.iloc[0]['group_name']
            info['group_type'] = g.iloc[0]['group_type']
            info['member_count'] = g.iloc[0]['member_count']
            info['admin_count'] = g.iloc[0]['admin_count']

        gm = self.group_members[(self.group_members['group_id'] == group_id) & (self.group_members['user_id'] == user_id)]
        if len(gm) > 0:
            info['user_role'] = gm.iloc[0]['role']
            info['group_muted_by_user'] = gm.iloc[0]['group_muted_by_user']
            info['messages_read_30d'] = gm.iloc[0]['messages_read_30d']
            info['replies_sent_30d'] = gm.iloc[0]['replies_sent_30d']
            info['notifications_dismissed_30d'] = gm.iloc[0]['notifications_dismissed_30d']
        return info

    def get_business_info(self, business_id, user_id):
        info = {}
        b = self.business_accounts[self.business_accounts['business_id'] == business_id]
        if len(b) > 0:
            b_row = b.iloc[0]
            info['display_name'] = b_row['display_name']
            info['category'] = b_row['category']
            info['verified'] = bool(b_row['verified'])
            info['official_domain'] = b_row['official_domain']
            info['domain_used_by_sender'] = b_row['domain_used_by_sender']
            info['account_age_days'] = b_row['account_age_days']
            info['user_reports_30d'] = b_row['user_reports_30d']
            info['domain_age_days'] = b_row['domain_used_by_sender_age_days']
            info['domain_mismatch'] = (str(b_row['official_domain']).lower() != str(b_row['domain_used_by_sender']).lower())

        ub = self.user_business_history[(self.user_business_history['business_id'] == business_id) & (self.user_business_history['user_id'] == user_id)]
        if len(ub) > 0:
            ub_row = ub.iloc[0]
            info['why_user_knows'] = ub_row['why_user_knows_account']
            info['allows_promotions'] = bool(ub_row['allows_promotions'])
            info['opted_out'] = pd.notna(ub_row['promotions_opted_out_at'])
            info['activity_count_180d'] = ub_row['activity_count_180d']
            info['messages_opened_30d'] = ub_row['messages_opened_30d']
            info['messages_dismissed_30d'] = ub_row['messages_dismissed_30d']
            info['messages_replied_30d'] = ub_row['messages_replied_30d']
        return info

    def get_user_historical_events(self, user_id, message_id):
        """Returns message event details for a historical message."""
        ev = self.message_events[(self.message_events['user_id'] == user_id) & (self.message_events['message_id'] == message_id)]
        if len(ev) > 0:
            return ev.iloc[0].to_dict()
        return {}

    def find_evidence_message_ids(self, message_row, full_text):
        """
        Finds relevant evidence message IDs from message_history.csv for this user/context.
        Returns a semicolon-separated string of message_ids (or 'none').
        """
        user_id = message_row['user_id']
        conv_type = message_row['conversation_type']
        group_id = message_row.get('group_id')
        business_id = message_row.get('business_id')
        sender_user_id = message_row.get('sender_user_id')

        # Filter history by user_id
        user_hist = self.message_history[self.message_history['user_id'] == user_id]
        if len(user_hist) == 0:
            return 'none'

        candidates = []

        for _, h_row in user_hist.iterrows():
            h_id = h_row['message_id']
            h_text = str(h_row.get('message_text', '')) if pd.notna(h_row.get('message_text')) else ''
            score = 0.0

            # Match sender / entity
            if conv_type == 'business' and pd.notna(business_id) and h_row.get('business_id') == business_id:
                score += 0.4
            elif conv_type == 'group' and pd.notna(group_id) and h_row.get('group_id') == group_id:
                score += 0.2
                if pd.notna(sender_user_id) and h_row.get('sender_user_id') == sender_user_id:
                    score += 0.3
            elif conv_type == 'personal' and pd.notna(sender_user_id) and h_row.get('sender_user_id') == sender_user_id:
                score += 0.5

            # Text similarity / overlap
            m_words = set(w for w in full_text.lower().split() if len(w) > 3)
            h_words = set(w for w in h_text.lower().split() if len(w) > 3)
            if m_words and h_words:
                jaccard = len(m_words & h_words) / len(m_words | h_words)
                score += jaccard * 0.6

            if score > 0.3:
                candidates.append((h_id, score))

        if not candidates:
            return 'none'

        # Sort candidates by score descending
        candidates.sort(key=lambda x: x[1], reverse=True)
        top_ids = [c[0] for c in candidates if c[1] > 0.35]
        
        if not top_ids:
            return 'none'

        # Keep up to 2 unique IDs
        selected = []
        for tid in top_ids:
            if tid not in selected:
                selected.append(tid)
            if len(selected) >= 2:
                break

        return ";".join(selected) if selected else 'none'
