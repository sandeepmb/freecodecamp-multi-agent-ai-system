# Generated from RoadmapPolicy.g4 by ANTLR 4.13.2
# encoding: utf-8
from antlr4 import *
from io import StringIO
import sys
if sys.version_info[1] > 5:
	from typing import TextIO
else:
	from typing.io import TextIO

def serializedATN():
    return [
        4,1,11,18,2,0,7,0,2,1,7,1,1,0,4,0,6,8,0,11,0,12,0,7,1,0,1,0,1,1,
        1,1,1,1,1,1,1,1,1,1,1,1,0,0,2,0,2,0,2,1,0,2,4,1,0,6,8,16,0,5,1,0,
        0,0,2,11,1,0,0,0,4,6,3,2,1,0,5,4,1,0,0,0,6,7,1,0,0,0,7,5,1,0,0,0,
        7,8,1,0,0,0,8,9,1,0,0,0,9,10,5,0,0,1,10,1,1,0,0,0,11,12,5,1,0,0,
        12,13,5,9,0,0,13,14,7,0,0,0,14,15,7,1,0,0,15,16,5,5,0,0,16,3,1,0,
        0,0,1,7
    ]

class RoadmapPolicyParser ( Parser ):

    grammarFileName = "RoadmapPolicy.g4"

    atn = ATNDeserializer().deserialize(serializedATN())

    decisionsToDFA = [ DFA(ds, i) for i, ds in enumerate(atn.decisionToState) ]

    sharedContextCache = PredictionContextCache()

    literalNames = [ "<INVALID>", "'require'", "'=='", "'>='", "'<='", "';'" ]

    symbolicNames = [ "<INVALID>", "<INVALID>", "<INVALID>", "<INVALID>", 
                      "<INVALID>", "<INVALID>", "BOOL", "INT", "STRING", 
                      "ID", "COMMENT", "WS" ]

    RULE_policy = 0
    RULE_ruleLine = 1

    ruleNames =  [ "policy", "ruleLine" ]

    EOF = Token.EOF
    T__0=1
    T__1=2
    T__2=3
    T__3=4
    T__4=5
    BOOL=6
    INT=7
    STRING=8
    ID=9
    COMMENT=10
    WS=11

    def __init__(self, input:TokenStream, output:TextIO = sys.stdout):
        super().__init__(input, output)
        self.checkVersion("4.13.2")
        self._interp = ParserATNSimulator(self, self.atn, self.decisionsToDFA, self.sharedContextCache)
        self._predicates = None




    class PolicyContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser

        def EOF(self):
            return self.getToken(RoadmapPolicyParser.EOF, 0)

        def ruleLine(self, i:int=None):
            if i is None:
                return self.getTypedRuleContexts(RoadmapPolicyParser.RuleLineContext)
            else:
                return self.getTypedRuleContext(RoadmapPolicyParser.RuleLineContext,i)


        def getRuleIndex(self):
            return RoadmapPolicyParser.RULE_policy

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitPolicy" ):
                return visitor.visitPolicy(self)
            else:
                return visitor.visitChildren(self)




    def policy(self):

        localctx = RoadmapPolicyParser.PolicyContext(self, self._ctx, self.state)
        self.enterRule(localctx, 0, self.RULE_policy)
        self._la = 0 # Token type
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 5 
            self._errHandler.sync(self)
            _la = self._input.LA(1)
            while True:
                self.state = 4
                self.ruleLine()
                self.state = 7 
                self._errHandler.sync(self)
                _la = self._input.LA(1)
                if not (_la==1):
                    break

            self.state = 9
            self.match(RoadmapPolicyParser.EOF)
        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx


    class RuleLineContext(ParserRuleContext):
        __slots__ = 'parser'

        def __init__(self, parser, parent:ParserRuleContext=None, invokingState:int=-1):
            super().__init__(parent, invokingState)
            self.parser = parser
            self.field = None # Token
            self.op = None # Token
            self.value = None # Token

        def ID(self):
            return self.getToken(RoadmapPolicyParser.ID, 0)

        def INT(self):
            return self.getToken(RoadmapPolicyParser.INT, 0)

        def BOOL(self):
            return self.getToken(RoadmapPolicyParser.BOOL, 0)

        def STRING(self):
            return self.getToken(RoadmapPolicyParser.STRING, 0)

        def getRuleIndex(self):
            return RoadmapPolicyParser.RULE_ruleLine

        def accept(self, visitor:ParseTreeVisitor):
            if hasattr( visitor, "visitRuleLine" ):
                return visitor.visitRuleLine(self)
            else:
                return visitor.visitChildren(self)




    def ruleLine(self):

        localctx = RoadmapPolicyParser.RuleLineContext(self, self._ctx, self.state)
        self.enterRule(localctx, 2, self.RULE_ruleLine)
        self._la = 0 # Token type
        try:
            self.enterOuterAlt(localctx, 1)
            self.state = 11
            self.match(RoadmapPolicyParser.T__0)
            self.state = 12
            localctx.field = self.match(RoadmapPolicyParser.ID)
            self.state = 13
            localctx.op = self._input.LT(1)
            _la = self._input.LA(1)
            if not((((_la) & ~0x3f) == 0 and ((1 << _la) & 28) != 0)):
                localctx.op = self._errHandler.recoverInline(self)
            else:
                self._errHandler.reportMatch(self)
                self.consume()
            self.state = 14
            localctx.value = self._input.LT(1)
            _la = self._input.LA(1)
            if not((((_la) & ~0x3f) == 0 and ((1 << _la) & 448) != 0)):
                localctx.value = self._errHandler.recoverInline(self)
            else:
                self._errHandler.reportMatch(self)
                self.consume()
            self.state = 15
            self.match(RoadmapPolicyParser.T__4)
        except RecognitionException as re:
            localctx.exception = re
            self._errHandler.reportError(self, re)
            self._errHandler.recover(self, re)
        finally:
            self.exitRule()
        return localctx





