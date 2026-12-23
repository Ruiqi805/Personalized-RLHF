"""Pack flat per-record arrays into the padded per-user layout used by grouped RPG."""

from dataclasses import dataclass

import numpy as np


@dataclass
class UserPanel:
    """Padded per-user arrays.

    x: (n_users, m_max, d); y, mask: (n_users, m_max).
    users[j] is the original id of row j. record_index[j, i] is the row of the
    flat input placed in slot i of user j (-1 for padding).
    """

    x: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    users: np.ndarray
    record_index: np.ndarray

    @property
    def n_users(self):
        return self.x.shape[0]

    def subset(self, rows):
        """Panel restricted to user rows ``rows`` (indices into ``users``)."""
        rows = np.asarray(rows)
        return UserPanel(
            self.x[rows], self.y[rows], self.mask[rows], self.users[rows], self.record_index[rows]
        )


def pack_users(features, user_ids, labels=None):
    """Group flat records by user.

    features : (N, d) feature vectors, e.g. phi(s, a+) - phi(s, a-).
    user_ids : (N,) user identifier of each record.
    labels   : (N,) 0/1 outcomes, optional. Defaults to all ones, which is the
               convention when every row is preferred-minus-rejected.

    Users are ordered by sorted id; each user's records keep their input order.
    """
    features = np.asarray(features, dtype=float)
    user_ids = np.asarray(user_ids)
    if features.ndim != 2 or len(features) != len(user_ids):
        raise ValueError("features must be (N, d) and user_ids must have length N")
    labels = np.ones(len(features)) if labels is None else np.asarray(labels, dtype=float)
    if labels.shape != (len(features),) or not np.all((labels == 0) | (labels == 1)):
        raise ValueError("labels must be 0/1 with length N")
    users, inverse, counts = np.unique(user_ids, return_inverse=True, return_counts=True)
    n, m_max, d = len(users), int(counts.max()), features.shape[1]
    x = np.zeros((n, m_max, d))
    y = np.zeros((n, m_max))
    mask = np.zeros((n, m_max))
    record_index = np.full((n, m_max), -1, dtype=np.int64)
    filled = np.zeros(n, dtype=np.int64)
    for row, j in enumerate(inverse):
        i = filled[j]
        x[j, i], y[j, i], mask[j, i], record_index[j, i] = features[row], labels[row], 1, row
        filled[j] += 1
    return UserPanel(x, y, mask, users, record_index)
