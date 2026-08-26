/* TEMPLATE GENERATED TESTCASE FILE
Filename: CWE190_Integer_Overflow__int_fscanf_add_01.c
Present only to check that the CWE filter excludes it.
*/

#include "std_testcase.h"

void CWE190_Integer_Overflow__int_fscanf_add_01_bad()
{
    int data;
    data = 0;
    fscanf(stdin, "%d", &data);
    {
        int result = data + 1;
        printIntLine(result);
    }
}
