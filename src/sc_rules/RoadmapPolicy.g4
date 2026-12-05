grammar RoadmapPolicy;

policy: ruleLine+ EOF;
ruleLine: 'require' field=ID op=('==' | '>=' | '<=') value=(INT | BOOL | STRING) ';';
BOOL: 'true' | 'false';
INT: '0' | [1-9][0-9]*;
STRING: '"' ~["\r\n]* '"';
ID: [a-z][a-z_]* '.' [a-z][a-z_]*;
COMMENT: '#' ~[\r\n]* -> skip;
WS: [ \t\r\n]+ -> skip;
