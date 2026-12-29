"""Follow the first few commitments and their updates, with a restart after execution."""

from cycle55 import Loop
from run55 import Inputs, World
from snapshot55 import dump, load


def demo():
    seed = 71
    env = World(seed)
    questions = Inputs(seed)
    agent = Loop(seed, env.obs, "rows")
    print(
        "turn location target planned sent predicted_before predicted_after received next_sensor0_at_pos updated"
    )
    for t in range(12):
        ticket = t + 1
        pos = int(questions.focus[t])
        target = int(questions.goals[t])
        plan, prior = agent.predict(ticket, pos, target, questions.orders[t])
        actual = (plan + 1) % 3
        after = agent.execute(ticket, actual)
        if ticket == 5:
            agent = load(dump(agent))
            assert agent.finished == 4 and agent.stage == "sent"
        frame, label, _ = env.step(actual, pos, questions.person)
        assert agent.net.steps == t and agent.actuator.steps == ticket
        agent.observe(ticket, frame, label)
        assert (agent.world == frame).all() and agent.net.steps == agent.finished == ticket
        print(
            ticket,
            pos,
            target,
            plan,
            actual,
            prior.argmax(),
            after.argmax(),
            label,
            int(agent.world[pos, 0]),
            agent.net.steps,
        )
    print("estimated P(sent | planned), row index is planned, column index is sent")
    print(agent.actuator.transition("rows").round(3))


if __name__ == "__main__":
    demo()
