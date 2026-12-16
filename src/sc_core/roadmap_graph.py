"""Immutable prerequisite graph of a study roadmap, with recursive path search."""


class RoadmapGraph:
    """
    An ordered set of study topics and the prerequisites of each.

    Abstraction function:
        AF(_titles, _prereqs) = the graph whose vertices are _titles, in study
        order, with an edge _titles[i] -> p for every p in _prereqs[i],
        meaning "p must be studied before _titles[i]".

    Representation invariant:
        - _titles and _prereqs are tuples of the same length
        - every title is a nonblank str, and titles are unique
        - _prereqs[i] is a tuple without duplicates
        - every member of _prereqs[i] is in _titles[:i]
          (so the graph has no cycles)

    Safety from rep exposure:
        Both fields are private tuples holding only str or tuples of str, all
        immutable. The constructor copies its input into new tuples, so later
        changes to the caller's lists cannot reach this object.
    """

    __slots__ = ("_titles", "_prereqs")

    def __init__(self, entries):
        """
        Args:
            entries: iterable of (title, prerequisite titles), in study order.

        Preconditions:
            titles are nonblank and unique; each prerequisite names a topic
            that appears earlier.

        Postconditions:
            the graph holds those topics in the given order, with repeated
            prerequisites of one topic listed once.

        Raises:
            ValueError: if a precondition does not hold.
        """
        titles, prereqs = [], []
        for title, needed in entries:
            if not isinstance(title, str) or not title.strip():
                raise ValueError("topic title must be nonblank text")
            if title in titles:
                raise ValueError(f"duplicate topic: {title!r}")
            unique = tuple(dict.fromkeys(needed))
            for name in unique:
                if name not in titles:
                    raise ValueError(f"{title!r} needs {name!r}, which is not an earlier topic")
            titles.append(title)
            prereqs.append(unique)
        self._titles = tuple(titles)
        self._prereqs = tuple(prereqs)
        assert self._check_rep()

    @classmethod
    def from_topics(cls, topics):
        """
        Build a graph from Topic objects, or their dict form after a checkpoint.

        Preconditions: each item has a title and a list of prerequisites.
        Postconditions: returns a graph independent of `topics`.
        Raises: ValueError as for the constructor.

        Contract:
            Preconditions: each of topics has a title and prerequisites.
            Postconditions: The graph is independent of topics.
            Returns: A new RoadmapGraph.
            Raises: ValueError for blank or duplicate titles or a prerequisite that is not earlier.
        """
        def read(topic):
            if isinstance(topic, dict):
                return topic["title"], topic.get("prerequisites", [])
            return topic.title, topic.prerequisites

        graph = cls(read(topic) for topic in topics)
        assert graph._check_rep()
        return graph

    def _check_rep(self):
        assert isinstance(self._titles, tuple) and isinstance(self._prereqs, tuple)
        assert len(self._titles) == len(self._prereqs)
        assert len(set(self._titles)) == len(self._titles)
        for i, title in enumerate(self._titles):
            assert isinstance(title, str) and title.strip()
            needed = self._prereqs[i]
            assert isinstance(needed, tuple) and len(set(needed)) == len(needed)
            assert all(name in self._titles[:i] for name in needed)
        return True

    def titles(self):
        """
        Preconditions: none.
        Postconditions: returns all titles in study order, as a tuple.

        Contract:
            Preconditions: None.
            Postconditions: The rep invariant holds; self is unchanged.
            Returns: All titles in study order, as a tuple.
            Raises: None.
        """
        assert self._check_rep()
        result = self._titles
        assert self._check_rep()
        return result

    def learning_path(self, title):
        """
        Everything to study, in order, to learn `title`.

        Preconditions: `title` is a topic in this graph.
        Postconditions: returns a tuple without duplicates, ending in `title`,
            holding exactly `title` and its direct and indirect prerequisites,
            each one after all of its own prerequisites.
        Raises: ValueError if `title` is not in the graph.

        Contract:
            Preconditions: title is in the graph.
            Postconditions: No duplicates; every topic follows its prerequisites; title is last.
            Returns: A tuple of title and all its direct and indirect prerequisites.
            Raises: ValueError if title is unknown.
        """
        assert self._check_rep()
        if title not in self._titles:
            raise ValueError(f"unknown topic: {title!r}")
        path = []
        self._visit(self._titles.index(title), set(), path)
        assert self._check_rep()
        return tuple(path)

    def _visit(self, index, seen, path):
        """
        Depth-first, post-order.

        Base case: the topic was already visited, or it has no prerequisites.
        Termination: every recursive call has a strictly smaller index (by the
        rep invariant), and indices are never negative.
        """
        if index in seen:
            return
        seen.add(index)
        for name in self._prereqs[index]:
            self._visit(self._titles.index(name), seen, path)
        path.append(self._titles[index])
