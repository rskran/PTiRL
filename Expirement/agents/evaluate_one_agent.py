import argparse
import numpy as np
import nasim

from dqn_agent import DQNAgent


def evaluate(policy_path, seed, episodes, epsilon):
    env = nasim.make_benchmark(
        "tiny",
        seed,
        fully_obs=True,
        flat_actions=True,
        flat_obs=True
    )

    agent = DQNAgent(
        env,
        seed=seed,
        training_steps=1,
        verbose=False
    )

    agent.load(policy_path)

    returns = []
    steps_list = []
    goals = []

    for i in range(episodes):
        ep_return, steps, goal = agent.run_eval_episode(
            render=True,
            eval_epsilon=epsilon
        )

        returns.append(ep_return)
        steps_list.append(steps)
        goals.append(goal)

        print(f"Episode {i+1}: return={ep_return}, steps={steps}, goal={goal}")

    print("\nFinal Evaluation Result")
    print("-----------------------")
    print(f"Policy: {policy_path}")
    print(f"Average Return: {np.mean(returns):.2f}")
    print(f"Std Return: {np.std(returns):.2f}")
    print(f"Average Steps: {np.mean(steps_list):.2f}")
    print(f"Success Rate: {np.mean(goals) * 100:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--epsilon", type=float, default=0.05)
    args = parser.parse_args()

    evaluate(args.policy, args.seed, args.episodes, args.epsilon)
