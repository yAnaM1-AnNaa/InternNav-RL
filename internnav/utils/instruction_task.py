class InstructionTask:
    """Run ordered instruction steps within an optional wall-clock budget."""

    def __init__(self, name, config):
        self.name = name
        instructions = config.get('instructions')
        if not isinstance(instructions, dict) or not instructions:
            raise ValueError(f'Task {name!r} requires a nonempty mapping of instructions')
        self.steps = list(instructions.items())
        self.total_time = config.get('total_time')
        self.index = 0
        self.deadline = None
        self.step_deadline = None
        self.step_outcomes = dict.fromkeys(config['instructions'], 'pending')

    @property
    def completed(self):
        return self.index == len(self.steps)

    def reset(self, now):
        self.step_outcomes = dict.fromkeys(self.step_outcomes, 'pending')
        self.index = 0
        self.deadline = None if self.total_time is None else now + self.total_time
        self.set_step_deadline(now)

    def set_step_deadline(self, now):
        self.step_deadline = None
        if self.deadline is not None and not self.completed:
            # Divide the remaining budget evenly among the remaining steps.
            self.step_deadline = now + (self.deadline - now) / (len(self.steps) - self.index)

    def update(self, now, *, stopped=False):
        """Consume at most one step transition. A deadline takes priority over a late STOP."""
        if self.completed:
            return False
        name = self.steps[self.index][0]
        if self.deadline is not None and now >= self.deadline:
            self.step_outcomes[name] = 'task_timeout'
            for remaining, _ in self.steps[self.index + 1:]:
                self.step_outcomes[remaining] = 'not_run'
            self.index = len(self.steps)
        elif self.step_deadline is not None and now >= self.step_deadline:
            self.step_outcomes[name] = 'step_timeout'
            self.index += 1
        elif stopped:
            self.step_outcomes[name] = 'stop'
            self.index += 1
        else:
            return False

        self.set_step_deadline(now)
        return True

    def advance(self, now):
        self.update(now, stopped=True)

    def instruction(self):
        name, text = self.steps[self.index]
        parts = '、'.join(key for key, _ in self.steps)
        return (
            f'Task name {self.name}, contains {parts}. '
            f'Now executing {self.index + 1} part ({name}), the specific instruction is {text}'
        )
