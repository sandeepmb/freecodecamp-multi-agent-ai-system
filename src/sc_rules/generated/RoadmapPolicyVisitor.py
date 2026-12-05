# Generated from RoadmapPolicy.g4 by ANTLR 4.13.2
from antlr4 import *
if "." in __name__:
    from .RoadmapPolicyParser import RoadmapPolicyParser
else:
    from RoadmapPolicyParser import RoadmapPolicyParser

# This class defines a complete generic visitor for a parse tree produced by RoadmapPolicyParser.

class RoadmapPolicyVisitor(ParseTreeVisitor):

    # Visit a parse tree produced by RoadmapPolicyParser#policy.
    def visitPolicy(self, ctx:RoadmapPolicyParser.PolicyContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RoadmapPolicyParser#ruleLine.
    def visitRuleLine(self, ctx:RoadmapPolicyParser.RuleLineContext):
        return self.visitChildren(ctx)



del RoadmapPolicyParser