class Lane:
    def __init__(self, points=None):
        self.points = points if points else []

    def __repr__(self):
        return f"Lane(points={self.points})"
