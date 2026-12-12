from internnav.agent.base import Agent
from internnav.agent.cma_agent import CmaAgent
from internnav.configs.agent import AgentCfg


@Agent.register('seq2seq')
class Seq2SeqAgent(CmaAgent):
    def __init__(self, config: AgentCfg):
        super().__init__(config)
