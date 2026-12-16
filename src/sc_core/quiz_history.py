"""Immutable history of quiz outcomes."""


class QuizHistory:
    """
    The quizzes taken so far, oldest first.

    Abstraction function:
        AF(_entries) = the sequence of quiz outcomes, where _entries[i] is
        (topic, score, weak concepts) of the i-th quiz.

    Representation invariant:
        - _entries is a tuple of 3-tuples (topic, score, weak)
        - topic is a str, and 0.0 <= score <= 1.0
        - weak is a tuple of distinct, nonblank str

    Safety from rep exposure:
        _entries is private and holds only tuples, str and float, which are
        immutable. Input collections are copied into new tuples, and every
        method returns a number or a new immutable object.
    """

    __slots__ = ("_entries",)

    def __init__(self):
        """Create an empty history."""
        self._entries = ()
        assert self._check_rep()

    @classmethod
    def from_results(cls, results):
        """
        Build a history from QuizResult objects or their dict form.

        Contract:
            Preconditions: results are QuizResults or dicts, scores in [0, 1].
            Postconditions: The history is independent of results.
            Returns: A new QuizHistory.
            Raises: ValueError for a score out of range.
        """
        history = cls()
        for result in results:
            history = history.add(result)
        assert history._check_rep()
        return history

    def _check_rep(self):
        assert isinstance(self._entries, tuple)
        for topic, score, weak in self._entries:
            assert isinstance(topic, str)
            assert 0.0 <= score <= 1.0
            assert isinstance(weak, tuple) and len(set(weak)) == len(weak)
            assert all(isinstance(w, str) and w.strip() for w in weak)
        return True

    def add(self, result):
        """
        Return a new history with `result` appended.

        Contract:
            Preconditions: result is a QuizResult or dict with a score in [0, 1].
            Postconditions: self is unchanged.
            Returns: A new history ending with result.
            Raises: ValueError for a score out of range.
        """
        assert self._check_rep()
        read = result.get if isinstance(result, dict) else lambda key, default: getattr(result, key)
        topic = str(read("topic", ""))
        score = float(read("score", 0.0))
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"score must be in [0, 1], got {score}")
        weak = tuple(dict.fromkeys(
            str(w) for w in read("weak_areas", ()) if str(w).strip()
        ))
        new = type(self)()
        new._entries = self._entries + ((topic, score, weak),)
        assert new._check_rep()
        assert self._check_rep()
        return new

    def __len__(self):
        """
        Return the number of quiz outcomes.

        Contract:
            Preconditions: None.
            Postconditions: self is unchanged and its representation is valid.
            Returns: The number of quiz outcomes.
            Raises: AssertionError if the representation invariant is violated.
        """
        assert self._check_rep()
        result = len(self._entries)
        assert self._check_rep()
        return result

    def average_score(self):
        """
        Mean score over all quizzes, or 0.0 if there are none.

        Contract:
            Preconditions: None.
            Postconditions: self is unchanged.
            Returns: The mean score, or 0.0 when empty.
            Raises: None.
        """
        assert self._check_rep()
        total = sum(score for _, score, _ in self._entries)
        result = total / len(self._entries) if self._entries else 0.0
        assert self._check_rep()
        return result

    def weak_areas(self):
        """
        Every weak concept, listed once, in the order first seen.

        Contract:
            Preconditions: None.
            Postconditions: self is unchanged.
            Returns: Distinct weak concepts in first-seen order, as a tuple.
            Raises: None.
        """
        assert self._check_rep()
        result = tuple(dict.fromkeys(w for _, _, weak in self._entries for w in weak))
        assert self._check_rep()
        return result
