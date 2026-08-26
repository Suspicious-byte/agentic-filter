/* TEMPLATE GENERATED TESTCASE FILE
Filename: CWE121_Stack_Based_Buffer_Overflow__CWE129_connect_socket_51a.c
The sink for this variant lives in the matching _51b.c file.
*/

#include "std_testcase.h"

void badSink(int data);

#ifndef OMITBAD

void CWE121_Stack_Based_Buffer_Overflow__CWE129_connect_socket_51_bad()
{
    int data;
    data = -1;
    badSink(data);
}

#endif /* OMITBAD */
